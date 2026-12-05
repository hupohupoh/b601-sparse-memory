"""Read-only event summaries and learned inter-event selection over a typed visual FIFO."""
import torch
from torch import nn
import torch.nn.functional as F
from visual_bank import EventBank, CAPACITY, D, SLOTS


class TypedBank(EventBank):
    def __init__(self, device, slots=SLOTS):
        super().__init__(device, slots)
        self.trigger_bits = torch.zeros((CAPACITY+7)//8, device=device, dtype=torch.uint8)

    @torch.no_grad()
    def write(self, tokens, t, trigger_type):
        j = self.cursor
        byte, bit = divmod(j, 8)
        self.trigger_bits[byte] &= 255 ^ (1 << bit)
        self.trigger_bits[byte] |= int(bool(trigger_type)) << bit
        super().write(tokens, t)

    def types(self):
        j = torch.arange(CAPACITY,device=self.times.device)
        return ((self.trigger_bits[j//8] >> (j%8)) & 1).long()


class HierarchicalReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(4,D)*.03)
        self.within = nn.MultiheadAttention(D,4,batch_first=True)
        self.event = nn.Sequential(nn.Linear(4*D,D),nn.LayerNorm(D),nn.GELU())
        self.place = nn.Linear(D,9)
        nn.init.zeros_(self.place.weight)
        nn.init.zeros_(self.place.bias)
        self.kind = nn.Embedding(2,D)
        self.relevance = nn.Sequential(nn.Linear(D,32),nn.GELU(),nn.Linear(32,1))
        self.q = nn.Linear(D,D)
        self.k = nn.Linear(D,D)
        self.time_gain = nn.Parameter(torch.zeros(()))
        self.order = nn.Sequential(nn.Linear(2*D,64),nn.GELU(),nn.Linear(64,1))
        self.register_buffer("freq",10000**(-torch.arange(0,D,2).float()/D))

    def pe(self,age):
        angle=age.float().unsqueeze(-1)*self.freq
        return torch.stack((angle.sin(),angle.cos()),-1).flatten(-2)

    def within_events(self, frozen, values):
        x=values.float()
        summary,_=self.within(self.queries.expand(len(x),-1,-1),x,x,need_weights=False)
        h=self.event(summary.flatten(1))
        # Preserve the prior event classifier; learn its correction at read time.
        return h, frozen.identify(frozen.pool(x)) + self.place(h)

    def across_events(self,h,place,current,times,types,visible,now,lag,release_only=False,blind=False):
        delta=now[:,None]-lag[:,None]-times[None,:]
        mask=visible & (delta>=0)
        if release_only:
            mask=mask & types.bool()
        typed=h if blind else h+self.kind(types)
        gate=self.relevance(typed).squeeze(-1)
        content=(self.q(current)[:,None]*(self.k(typed)[None]+self.pe(delta.clamp_min(0)))).sum(-1)/D**.5
        # Recency is a prior for "latest at cutoff"; relevance stays soft on the full bank.
        score=content+F.logsigmoid(gate)[None]-delta.clamp_min(0)*self.time_gain.exp().clamp(max=8)/48.
        mix=score.masked_fill(~mask,-1e9).softmax(-1)*mask
        prob=place.softmax(-1)
        recall=mix@prob
        recall=recall + (~mask.any(1))[:,None]/9.
        # Each output query asks whether that cell has evidence in at least one event.
        evidence=(prob*gate.sigmoid()[:,None]).clamp(max=1-1e-6)
        occupancy=-torch.expm1(mask.float()@torch.log1p(-evidence))
        return recall,occupancy,gate,mix

    def read_bank(self,frozen,bank,current,now,lag,release_only=False):
        """One live query; summaries and output classes are temporary read-time tensors."""
        h,place=self.within_events(frozen,bank.values)
        return self.across_events(h,place,current,bank.times,bank.types(),(bank.times>=0)[None],
                                  now,lag,release_only)[:2]


