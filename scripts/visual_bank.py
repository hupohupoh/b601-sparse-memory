"""Fixed-capacity visual-only event bank and trainable readout (frame times in source frames)."""
import math

import torch
from torch import nn
import torch.nn.functional as F

D = 128
SLOTS = 104
CAPACITY = 16


class CrossLayerTokenFusion(nn.Module):
    def __init__(self, geometry, geo_dim=768, deep_dim=960):
        super().__init__()
        self.geom = nn.LayerNorm(geo_dim) if geometry else None
        self.semantic = nn.LayerNorm(deep_dim)
        self.project = nn.Linear(deep_dim + (geo_dim if geometry else 0), D)
        self.position = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, D))

    def forward(self, geo, deep, xyz):
        final = self.semantic(deep.float())
        feats = torch.cat((self.geom(geo.float()), final), -1) if self.geom is not None else final
        return self.project(feats) + self.position(xyz.float())


class EventBank:
    """Rows hold one event's FP16 tokens. Position is encoded in the token. -1 means empty."""
    def __init__(self, device, slots=SLOTS):
        self.values = torch.zeros(CAPACITY, slots, D, device=device, dtype=torch.float16)
        self.times = torch.full((CAPACITY,), -1, dtype=torch.int32, device=device)
        self.cursor = 0

    @torch.no_grad()
    def write(self, tokens, t):
        self.values[self.cursor].copy_(tokens)
        self.times[self.cursor] = t
        self.cursor = (self.cursor + 1) % CAPACITY


class VisualReader(nn.Module):
    def __init__(self, geometry, memory):
        super().__init__()
        self.fusion = CrossLayerTokenFusion(geometry)
        self.salience = nn.Linear(D, 1)
        self.norm = nn.LayerNorm(D)
        self.query = nn.Linear(D, D)
        self.key = nn.Linear(D, D)
        self.value = nn.Linear(D, D)
        self.out = nn.Linear(D, D)
        self.query_type = nn.Parameter(torch.zeros(2, D))
        self.register_buffer("freq", 1 / 10000 ** (torch.arange(0,D,2).float()/D))
        self.recall = nn.Sequential(nn.LayerNorm(D), nn.Linear(D,9))
        self.progress = nn.Sequential(nn.LayerNorm(D), nn.Linear(D,9))
        self.location = nn.Sequential(nn.LayerNorm(D), nn.Linear(D,2), nn.Sigmoid())
        self.identify = nn.Linear(D,9)
        self.memory = memory

    def pool(self, x):
        return self.norm((self.salience(x).softmax(-2)*x).sum(-2))

    def pe(self, age):
        angle = age.float().unsqueeze(-1) * self.freq
        return torch.stack((angle.sin(),angle.cos()),-1).flatten(-2)

    def context(self, current, values, times, now, lag, progress):
        # Query asks about cutoff now-lag. Current visual context and lag are available to all arms.
        q = current + self.query_type[progress.long()] + self.pe(lag)
        if not self.memory:
            return q
        cutoff = now - lag
        mask = (times >= 0) & (times <= cutoff[:,None])
        age = (now[:,None] - times).clamp_min(0)
        # Cross-attention with four heads. Time encodings operate on the key side.
        k = self.key(values.float()) + self.pe(age)[:,:,None,:]
        v = self.value(values.float())
        n = len(q)
        def heads(x):
            return x.reshape(n,-1,4,D//4).transpose(1,2)
        scores = heads(self.query(q)) @ heads(k).transpose(-1,-2) / math.sqrt(D//4)
        valid = mask.repeat_interleave(SLOTS,1)[:,None,None]
        # Zero output on an empty bank, including readout bias.
        weights = scores.masked_fill(~valid, -1e9).softmax(-1) * valid
        read = (weights @ heads(v)).reshape(n,D)
        return q + self.out(read) * mask.any(1,keepdim=True)

