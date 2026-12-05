"""Frozen stage-three memory. The only persistent bank fields are visual values, capture times and trigger bits."""
from pathlib import Path
import json
import numpy as np
import torch
from hierarchical_memory import TypedBank, HierarchicalReader
from train_visual import sample_tokens
from visual_bank import VisualReader


class WriteClock:
    def __init__(self, offset):
        self.offset=offset
        self.pending=None

    def tick(self,t,edge,novelty,end=False,close=False):
        # A newer trigger supersedes an outstanding capture; the next segment never supplies pixels.
        if edge or novelty or close:
            self.pending=None
        if edge:
            self.pending=int(t)
        if self.pending is not None and (t>=self.pending+self.offset or end):
            original=self.pending
            self.pending=None
            return True,original
        if novelty and not edge:
            return False,int(t)
        return None


def pack(tokens,positions,budget):
    """Spatial pooling separately per camera; 104 is bit-identical to the previous visual payload."""
    if budget not in (8,16,32,104): raise ValueError(budget)
    if budget==104: return tokens.half()
    n=len(tokens)
    xy=(positions[...,:2].float()*16).long().clamp(0,15)
    x,y=xy[...,0],xy[...,1]
    morton=torch.zeros_like(x)
    for b in range(4):
        morton|=((x>>b)&1)<<(2*b)
        morton|=((y>>b)&1)<<(2*b+1)
    ids=morton.reshape(n,2,52).argsort(-1)
    ordered=tokens.reshape(n,2,52,128).gather(2,ids[...,None].expand(-1,-1,-1,128))
    return torch.stack([part.mean(2) for part in ordered.tensor_split(budget//2,dim=2)],2).reshape(n,budget,128).half()


class FrozenStage3:
    def __init__(self,weights,reader_weights,arm="main"):
        self.arm=arm
        self.mode="native" if arm=="native_main" else "attention"
        self.front=VisualReader(True,True).cuda().eval().requires_grad_(False)
        self.front.load_state_dict(torch.load(Path(weights)/f"{arm}.pt",weights_only=True))
        self.reader=HierarchicalReader().cuda().eval().requires_grad_(False)
        self.reader.load_state_dict(torch.load(Path(reader_weights)/f"{arm}.pt",weights_only=True))
        self.threshold=json.loads((Path(weights)/f"{arm}.json").read_text())["threshold"]
        with np.load(Path(weights)/"channel_stats.npz") as s:
            self.stats={k:[s[f"{k}_{i}"] for i in range(2)] for k in ("geo","deep")}

    def encode(self,features,mode):
        arrays,scene=sample_tokens(features,mode,self.stats)
        x=[torch.from_numpy(v).cuda() for v in arrays]
        return self.front.fusion(*x),x[2],scene


class LiveMemory:
    def __init__(self,net,budget,offset):
        self.net=net
        self.bank=TypedBank("cuda",budget)
        self.clock=WriteClock(offset)
        self.scene=None
        self.last_trigger=-10000

    def trigger(self,t,edge,tick,scene):
        novel=False
        if tick:
            scene=scene/max(np.linalg.norm(scene),1e-8)
            novel=self.scene is not None and 1-float(self.scene@scene)>self.net.threshold and t-self.last_trigger>=48
            self.scene=scene
        if edge or novel: self.last_trigger=int(t)
        return bool(novel)

    def read(self,current,t,lag):
        return self.net.reader.read_bank(self.net.front,self.bank,current,torch.tensor([t],device="cuda"),
                                         torch.tensor([lag],device="cuda"))
