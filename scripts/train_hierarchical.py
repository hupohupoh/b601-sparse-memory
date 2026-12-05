"""Train stage two on existing frozen fused tokens. Replay identical physical FIFO snapshots."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from hierarchical_memory import TypedBank, HierarchicalReader
from train_visual import assemble,setup,tensor
from visual_bank import VisualReader


@torch.no_grad()
def prepare(g,frozen):
    tokens=frozen.fusion(*g.pop("x"))
    writes=g["writes"]
    ts=g["t"][writes]
    current=frozen.pool(tokens)
    bank=TypedBank("cuda")
    queries=g["queries"]
    ids=[q[0] for q in queries]
    unique=sorted(set(ids))
    visible={}
    j=0
    saved=[]
    kind=[]
    # Reuse event computations in offline batches. Eligibility is copied from the actual live FIFO.
    for i in sorted(set(unique) | set(writes)):
        if i in unique:
            visible[i]=np.isin(ts,bank.times.cpu().numpy())
        if j<len(writes) and writes[j]==i:
            slot=bank.cursor
            bank.write(tokens[i],int(ts[j]),g["edge"][i])
            saved.append(bank.values[slot].clone())
            kind.append(int(bank.types()[slot]))
            assert kind[-1]==int(g["edge"][i])
            j+=1
    return dict(src=g["src"],train=g["train"],x=torch.stack(saved),ts=tensor(ts),kind=tensor(kind),
                event_y=tensor(g["y"][writes]),current=current[ids],now=tensor(g["t"][ids]),
                lag=tensor([q[1] for q in queries]),target=tensor([q[2] for q in queries]),
                bits=tensor(np.stack([q[3] for q in queries])).float(),visible=tensor([visible[i] for i in ids]))


def training_loss(net,g,frozen):
    h,y=net.within_events(frozen,g["x"])
    recall,occ,gate,mix=net.across_events(h,y,g["current"],g["ts"],g["kind"],g["visible"],g["now"],g["lag"])
    p=g["lag"]==0
    edges=g["kind"].bool()
    # Eligible latest release is a retrieval target only during training.
    good=g["visible"] & edges & (g["ts"][None]<= (g["now"]-g["lag"])[:,None])
    latest=g["ts"].expand_as(good).masked_fill(~good,-1).argmax(-1)
    take=(~p)&good.any(1)
    rank=-mix[take,latest[take]].clamp_min(1e-8).log().mean()
    # Balanced ordered/reversed release pairs; their label is temporal precedence.
    ix=torch.where(edges)[0]
    a,b=torch.triu_indices(len(ix),len(ix),offset=1,device=h.device)
    e=h[ix]+net.pe(g["ts"][ix]-g["ts"][ix][0])
    first=torch.cat((e[a],e[b]),1)
    reverse=torch.cat((e[b],e[a]),1)
    order=(F.softplus(-net.order(first)).mean()+F.softplus(net.order(reverse)).mean())/2
    return (F.nll_loss(recall[~p].clamp_min(1e-8).log(),g["target"][~p])+
            F.binary_cross_entropy(occ[p].clamp(1e-6,1-1e-6),g["bits"][p])+
            .6*F.cross_entropy(y[edges],g["event_y"][edges])+
            .4*F.binary_cross_entropy_with_logits(gate,edges.float())+.35*rank+.15*order)


def record(rows,g,name,recall,occ):
    chosen=recall.argmax(-1)
    for i,lag in enumerate(g["lag"].tolist()):
        truth=g["bits"][i].bool()
        predicted=occ[i]>.5
        fp=int((~truth & predicted).sum()) if lag==0 else 0
        fn=int((truth & ~predicted).sum()) if lag==0 else 0
        rows.append(dict(src=g["src"],mode=name,t=int(g["now"][i]),lag=lag,
                         correct=int(chosen[i]==g["target"][i]) if lag else int(fp+fn==0),
                         fp=fp,fn=fn,target=int(g["target"][i]),prediction=int(chosen[i]) if lag else -1,
                         bits="".join(str(int(x)) for x in predicted.tolist()) if not lag else "",
                         truth_bits="".join(str(int(x)) for x in truth.tolist()) if not lag else ""))


@torch.inference_mode()
def evaluate(net,g,frozen,rows,events):
    h,y=net.within_events(frozen,g["x"])
    for name in ("full","release_only","blind_type"):
        recall,occ,gate,_=net.across_events(h,y,g["current"],g["ts"],g["kind"],g["visible"],
                    g["now"],g["lag"],release_only=name=="release_only",blind=name=="blind_type")
        record(rows,g,name,recall,occ)
        if name=="full":
            old=frozen.identify(frozen.pool(g["x"].float())).argmax(1)
            for j,t in enumerate(g["ts"].tolist()):
                events.append(dict(src=g["src"],t=t,trigger=int(g["kind"][j]),weight=float(gate[j].sigmoid()),
                    old_class=int(old[j]),new_class=int(y[j].argmax()),target=int(g["event_y"][j]) if g["kind"][j] else -1))
    for name in ("old_full","old_release_only"):
        cls,occ=[],[]
        for i in range(len(g["now"])):
            valid=g["visible"][i] & ((name=="old_full")|g["kind"].bool())
            # Retain one empty masked slot when no eligible historical write exists.
            v,ts=g["x"][valid],g["ts"][valid]
            if not len(v): v,ts=g["x"][:1]*0,g["ts"][:1]*0-1
            ctx=frozen.context(g["current"][i:i+1],v[None],ts[None],g["now"][i:i+1],
                               g["lag"][i:i+1],g["lag"][i:i+1]==0)
            cls.append(frozen.recall(ctx))
            occ.append(frozen.progress(ctx).sigmoid())
        record(rows,g,name,torch.cat(cls),torch.cat(occ))


def main(a):
    torch.manual_seed(431)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    rng=np.random.default_rng(431)
    with np.load(a.weights/"channel_stats.npz") as stats:
        groups=assemble(sorted(a.cache.glob("ep*.npz")),"native" if a.arm=="native_main" else "attention",
                        {k:[stats[f"{k}_{i}"] for i in range(2)] for k in ("geo","deep")})
    frozen=VisualReader(True,True).cuda().eval().requires_grad_(False)
    frozen.load_state_dict(torch.load(a.weights/f"{a.arm}.pt",weights_only=True))
    config=json.loads((a.weights/f"{a.arm}.json").read_text())
    data=[]
    for g in groups:
        setup(g,config["threshold"])
        assert len(g["writes"])==config["writes"][g["src"]]
        data.append(prepare(g,frozen))
    train=[g for g in data if g["train"]]
    assert len(train)==9 and len(data)==11
    torch.manual_seed(431)
    net=HierarchicalReader().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.01)
    history=[]
    for epoch in range(40):
        losses=[]
        for idx in rng.permutation(len(train)):
            optim.zero_grad(set_to_none=True)
            loss=training_loss(net,train[idx],frozen)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optim.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    a.out.mkdir(exist_ok=True,parents=True)
    net.eval()
    torch.save(net.state_dict(),a.out/f"{a.arm}.pt")
    rows,events=[],[]
    for g in data:
        if not g["train"]: evaluate(net,g,frozen,rows,events)
    pd.DataFrame(rows).to_csv(a.out/f"{a.arm}_queries.csv",index=False)
    pd.DataFrame(events).to_csv(a.out/f"{a.arm}_events.csv",index=False)
    (a.out/f"{a.arm}_training.json").write_text(json.dumps(dict(epochs=40,seed=431,loss=history,threshold=config["threshold"]),indent=2))
    print(a.arm,history[0],history[-1],len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("cache","weights","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--arm",choices=["main","native_main"],required=True)
    main(p.parse_args())

