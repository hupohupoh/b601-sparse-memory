"""Train frozen-backbone visual memory arms, then evaluate once on the release split."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from visual_bank import CAPACITY, D, SLOTS, EventBank, VisualReader

LAGS = (200,500,1000)
ARMS = ("current", "final", "uniform", "main")


def moments(paths, key):
    sums = squares = None
    count = 0
    for p in paths:
        with np.load(p) as d:
            if str(d["split"]) != "train":
                continue
            x = d[key][::4].reshape(-1,d[key].shape[-1]).astype(np.float64)
            s, ss = x.sum(0), (x*x).sum(0)
            sums = s if sums is None else sums+s
            squares = ss if squares is None else squares+ss
            count += len(x)
    mean = sums / count
    sd = np.sqrt(np.maximum(squares / count - mean**2, 1e-8))
    return mean.astype("f"), sd.astype("f")


def sample_tokens(d, method, stats):
    deep = (d["deep"] - stats["deep"][0]) / stats["deep"][1]
    geo = (d["geo"].astype("f") - stats["geo"][0]) / stats["geo"][1]
    global_scene = deep.mean(2).reshape(len(deep),-1)
    if method == "native":
        fine = d["rank_ids"].astype(int)
        parents = (fine//32//4)*8 + fine%32//4
        n = len(deep)
        cam = np.arange(2)[None,:,None]
        v = deep[np.arange(n)[:,None,None],cam,parents].reshape(n,2,52,4,-1).mean(3)
        g = (d["rank_geo"].astype("f") - stats["geo"][0]) / stats["geo"][1]
        xy = np.stack([(fine%32+.5)/32, (fine//32+.5)/32, np.broadcast_to(cam,fine.shape)],-1)
        xyz = xy.reshape(n,2,52,4,3).mean(3)
        return [x.reshape(n,SLOTS,-1).astype("float16") for x in (g,v,xyz)], global_scene
    if method == "uniform":
        ids = np.broadcast_to(((np.arange(13)+.5)*64/13).astype(int), deep.shape[:2]+(13,))
    else:
        ids = np.argsort(-d["score"],axis=-1,kind="stable")[:,:,:13]
    n = len(deep)
    batch, cam = np.arange(n)[:,None,None], np.arange(2)[None,:,None]
    # Each selected 4x4 native parent contributes four geometrically aligned quadrants.
    fine = ((ids//8*2)*16 + ids%8*2)[...,None] + np.array([0,1,16,17])
    fine = fine.reshape(n,2,52)
    g = geo[batch,cam,fine].reshape(n,SLOTS,-1)
    v = deep[batch,cam,np.repeat(ids,4,-1)].reshape(n,SLOTS,-1)
    xy = np.stack([(fine%16+.5)/16, (fine//16+.5)/16, np.broadcast_to(cam,fine.shape)], -1)
    return [a.astype("float16") for a in (g,v,xy.reshape(n,SLOTS,3))], global_scene


def assemble(paths, method, stats):
    points = pd.read_csv(Path(__file__).with_name("front_landmarks.csv")).set_index("episode")
    groups = defaultdict(list)
    for p in paths:
        ep = int(p.stem[2:])
        with np.load(p) as d:
            tokens, scene = sample_tokens(d, method, stats)
            f = d["frames"]
            diag = d["diag"]
            xy = np.full((len(f),2), np.nan,np.float32)
            if ep in points.index:
                coords = points.loc[ep].to_numpy().reshape(4,2)[[0,2,3]]
                for ff, pair in zip(diag,coords):
                    xy[f==ff] = pair/[320,180]
            groups[str(d["src"])].append(dict(src=str(d["src"]), train=str(d["split"])=="train",
                tokens=tokens, scene=scene, t=f+int(d["start"]), periodic=f%12==0, edge=d["edges"],
                release=f==diag[-1], y=np.full(len(f),int(d["label"])), xy=xy))
    output = []
    for src, eps in groups.items():
        eps.sort(key=lambda x:x["t"][0])
        g = {key:np.concatenate([e[key] for e in eps]) for key in ("t","periodic","edge","release","y","xy","scene")}
        assert np.all(np.diff(g["t"])>0)
        g.update(src=src,train=eps[0]["train"], x=[torch.from_numpy(np.concatenate([e["tokens"][k] for e in eps])).cuda() for k in range(3)])
        i = np.flatnonzero(g["periodic"])
        v = g.pop("scene")[i]
        v = v / np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        g["novel"] = np.full(len(g["t"]),-np.inf)
        g["novel"][i[1:]] = 1-(v[:-1]*v[1:]).sum(1)
        output.append(g)
    assert sum(g["train"] for g in output)==9 and len(output)==11
    return output


def setup(g, threshold):
    # Labels below construct targets only. Write decisions depend on edge, visual novelty and time.
    last = -10000
    writes = []
    queries = []
    events = np.flatnonzero(g["release"])
    times = g["t"]
    for i,t in enumerate(times):
        if g["edge"][i] or (g["novel"][i]>threshold and t-last>=48):
            writes.append(i)
            last = t
        if g["periodic"][i]:
            for lag in LAGS:
                prior = events[times[events]<=t-lag]
                if len(prior):
                    queries.append((i,lag,int(g["y"][prior[-1]]),np.zeros(9)))
        if g["release"][i]:
            prior = events[times[events]<t]
            if len(prior):
                used = np.zeros(9)
                used[g["y"][prior]] = 1
                queries.append((i,0,-1,used))
    g["writes"], g["queries"] = writes,queries


def snapshots(model,g,tokens,queries):
    # Pre-update snapshot taken once per queried time, detached fixed-size storage, reset per source.
    bank = EventBank(tokens.device)
    want = sorted(set(q[0] for q in queries))
    snapshots, clocks, mapping = [],[],{}
    j = 0
    for i in want:
        while j < len(g["writes"]) and g["writes"][j]<i:
            e = g["writes"][j]
            bank.write(tokens[e], int(g["t"][e]))
            j+=1
        mapping[i]=len(snapshots)
        snapshots.append(bank.values.clone())
        clocks.append(bank.times.clone())
    return torch.stack(snapshots), torch.stack(clocks),mapping


def tensor(x):
    return torch.as_tensor(np.asarray(x), device="cuda")


def run_group(model,g,optimizer,rng):
    train = optimizer is not None
    queries = g["queries"]
    if train:
        recall = [q for q in queries if q[1]]
        subset = rng.choice(len(recall),min(30,len(recall)),replace=False)
        queries = [recall[i] for i in subset]+[q for q in queries if not q[1]]
    tokens = model.fusion(*g["x"])
    pooled = model.pool(tokens)
    if model.memory:
        values,times,mapping = snapshots(model,g,tokens,queries)
        assert not values.requires_grad
    losses, records = [],[]
    # Limit activation size; scale chunk losses by total query counts.
    nr = sum(q[1]>0 for q in queries)
    npg = len(queries)-nr
    for j in range(0,len(queries),12):
        chunk = queries[j:j+12]
        idx = [q[0] for q in chunk]
        lag = tensor([q[1] for q in chunk])
        prog = lag==0
        v = tm = None
        if model.memory:
            loc = [mapping[i] for i in idx]
            v,tm = values[loc],times[loc]
        ctx = model.context(pooled[idx],v,tm,tensor(g["t"][idx]),lag,prog)
        cls = model.recall(ctx)
        bits = model.progress(ctx)
        y = tensor([q[2] for q in chunk])
        used = tensor(np.stack([q[3] for q in chunk])).float()
        if (~prog).any():
            losses.append(F.cross_entropy(cls[~prog],y[~prog],reduction="sum") / nr)
        if prog.any():
            losses.append(F.binary_cross_entropy_with_logits(bits[prog],used[prog],reduction="sum")/(9*npg))
        if not train:
            ok = torch.where(prog, ((bits>0)==used).all(-1), cls.argmax(-1)==y)
            records.extend(dict(src=g["src"],time=int(g["t"][i]),metric=f"recall{q[1]}" if q[1] else "progress",
                                value=int(c)) for i,q,c in zip(idx,chunk,ok.tolist()))
    # Current-step supervision trains fusion through current features despite detached historical writes.
    edges = np.flatnonzero(g["edge"])
    if len(edges):
        logit = model.identify(pooled[edges])
        losses.append(F.cross_entropy(logit,tensor(g["y"][edges])))
    ids = np.flatnonzero(np.isfinite(g["xy"][:,0]))
    if len(ids):
        xy = model.location(pooled[ids])
        err = xy-tensor(g["xy"][ids])
        losses.append(12*err.square().mean())
        if not train:
            records.extend(dict(src=g["src"],time=int(g["t"][i]),metric="geometry_px",value=float(v))
                           for i,v in zip(ids,(err*tensor([1280,720])).norm(dim=-1).tolist()))
    loss = sum(losses)
    if train:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
    return loss.item(),records


def benchmark(model, g):
    bank = EventBank("cuda")
    tok = model.fusion(*(v[:1] for v in g["x"]))
    q = model.pool(tok)
    for i in range(CAPACITY):
        bank.write(tok[0],i*32)
    now,lag,flag=tensor([850]),tensor([200]),tensor([False])
    def bench(fn):
        for _ in range(10): fn()
        torch.cuda.synchronize()
        samples=[]
        for _ in range(100):
            t=time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-t)*1000)
        return [float(np.median(samples)),float(np.percentile(samples,95))]
    read=bench(lambda:model.context(q,bank.values[None],bank.times[None],now,lag,flag))
    base=VisualReader(model.fusion.geom is not None,False).cuda()
    direct=bench(lambda:base.context(q,None,None,now,lag,flag))
    return dict(read_ms=read, no_bank_ms=direct, extra_ms=read[0]-direct[0] if model.memory else 0.,
                bank_bytes=bank.values.nbytes+bank.times.nbytes if model.memory else 0,
                tokens_per_write=SLOTS if model.memory else 0, params=sum(p.numel() for p in model.parameters()))


def main(a):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    paths=sorted(a.cache.glob("ep*.npz"))
    assert len(paths)==98
    a.out.mkdir(parents=True,exist_ok=True)
    stats={k:moments(paths,k) for k in ("geo","deep")}
    np.savez(a.out/"channel_stats.npz",**{f"{k}_{i}":v for k,items in stats.items() for i,v in enumerate(items)})
    for mode in a.modes:
        groups=assemble(paths,mode,stats)
        train=[g for g in groups if g["train"]]
        threshold=float(np.quantile(np.concatenate([g["novel"][np.isfinite(g["novel"])] for g in train]),.85))
        for g in groups: setup(g,threshold)
        for arm in {"attention": ("current","final","main"), "uniform": ("uniform",),
                    "native": ("native_final","native_main")}[mode]:
            torch.manual_seed(431)
            rng=np.random.default_rng(431)
            model=VisualReader(arm not in ("final","native_final"),arm!="current").cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.00035,weight_decay=.01)
            history=[]
            for epoch in range(a.epochs):
                loss=[]
                for idx in rng.permutation(len(train)):
                    loss.append(run_group(model,train[idx],opt,rng)[0])
                history.append(float(np.mean(loss)))
                if (epoch+1)%10==0: print(arm,epoch+1,history[-1],flush=True)
            model.eval()
            with torch.inference_mode():
                rows=[]
                for g in groups:
                    if not g["train"]: rows.extend(run_group(model,g,None,rng)[1])
                cost=benchmark(model,groups[0])
            cost.update(threshold=threshold,epochs=a.epochs,train_loss=history,
                        writes={g["src"]:len(g["writes"]) for g in groups},
                        command_writes={g["src"]:int(g["edge"].sum()) for g in groups})
            (a.out/f"{arm}.json").write_text(json.dumps(cost,indent=2))
            pd.DataFrame(rows).to_csv(a.out/f"{arm}.csv",index=False)
            torch.save(model.state_dict(),a.out/f"{arm}.pt")
            print("finished",arm,flush=True)
        del groups,train


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--modes",nargs="+",choices=["attention","uniform","native"],default=["attention","uniform","native"])
    main(p.parse_args())

