"""Run frozen timing comparisons, lock timing using training sources, then benchmark paired write budgets."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stage3_runtime import FrozenStage3,LiveMemory,TypedBank,pack

from stream_visual import CommandEdge

LAGS=(200,500,1000)


def cell_coverage(scores,label):
    n=round(len(scores)**.5); step=720/n
    ids=np.argsort(-scores,kind="stable")[:round(n*n*.203125)]
    x=[161,174,187][label%3]*4-280; y=[70,83,96][label//3]*4
    left=ids%n*step; top=ids//n*step
    return float((np.maximum(0,np.minimum(left+step,x+24)-np.maximum(left,x-24))*
                  np.maximum(0,np.minimum(top+step,y+24)-np.maximum(top,y-24))).sum()/48**2)


def load_sources(net,cache,mode,commands):
    sources={}
    for path in sorted(cache.glob("ep*.npz")):
        with np.load(path) as d:
            fs=d["frames"]; t=fs+int(d["start"]); close,mid,opened=d["diag"]
            x,pos,scene=net.encode(d,net.mode)
            mem,mp=(x,pos) if mode==net.mode else net.encode(d,mode)[:2]
            ep=int(path.stem[2:]); src=str(d["src"])
            g=sources.setdefault(src,dict(src=src,train=str(d["split"])=="train",parts=[]))
            scores=d["native" if mode=="native" else "score"][:,0]
            g["parts"].append(dict(t=t,f=fs,start=int(d["start"]),end=int(d["start"]+d["length"]-1),
                x=mem,pos=mp,q=net.front.pool(x),scene=scene,edge=d["edges"],ep=ep,
                close=close,opened=opened,label=int(d["label"]),scores=scores))
    assert len(sources)==11 and sum(g["train"] for g in sources.values())==9
    for g in sources.values():
        parts=sorted(g.pop("parts"),key=lambda e:e["start"])
        g["raw_segments"]=[(e["start"],commands[e["ep"]]) for e in parts]
        for k in ("x","pos","q"): g[k]=torch.cat([e[k] for e in parts])
        for k in ("f","t","scene","edge","scores"): g[k]=np.concatenate([e[k] for e in parts])
        for k in ("ep","end","label"): g[k]=np.concatenate([np.full(len(e["t"]),e[k]) for e in parts])
        for k in ("close","opened"):g[k]=np.concatenate([e["f"]==e[k] for e in parts])
        assert np.all(np.diff(g["t"])>0)
        ids=np.flatnonzero(g["f"]%12==0); v=g["scene"][ids]
        v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        novelty=np.full(len(g["t"]),-np.inf)
        novelty[ids[1:]]=1-(v[1:]*v[:-1]).sum(1)
        last=-10000
        g["triggers"]=[]
        for i,t in enumerate(g["t"]):
            if g["edge"][i] or (novelty[i]>net.threshold and t-last>=48):
                g["triggers"].append(i);last=t
        releases=np.flatnonzero(g["opened"])
        qs=[]
        for i,t in enumerate(g["t"]):
            if g["f"][i]%12==0:
                for lag in LAGS:
                    past=releases[g["t"][releases]<=t-lag]
                    if len(past): qs.append((i,lag,int(g["label"][past[-1]])))
            if g["opened"][i]:
                past=releases[releases<i]
                if len(past): qs.append((i,0,sum(1<<int(k) for k in set(g["label"][past]))))
        g["queries"]=qs
    return list(sources.values())


def schedule(g,offset):
    items=[]
    barriers=set(g["triggers"])|set(np.flatnonzero(g["close"]))
    for i in g["triggers"]:
        t=g["t"][i]; kind=bool(g["edge"][i]); when=min(t+offset,g["end"][i]) if kind else t
        if kind and any(t<g["t"][j]<=when for j in barriers): continue
        j=int(np.searchsorted(g["t"],when))
        assert g["t"][j]==when and g["ep"][j]==g["ep"][i]
        items.append((i,j,kind))
    return sorted(items,key=lambda v:v[1])


def bits(x):
    return sum(1<<i for i,b in enumerate(x.tolist()) if b>.5)


def evaluate(net,g,mode,budget,offset,replay=False):
    token=pack(g["x"],g["pos"],budget)
    sched=schedule(g,offset)
    original,writes,kinds=zip(*sched)
    w=np.asarray(writes); wt=g["t"][w]
    # Analytical chronological eligibility; verified against a separately driven ring below.
    qidx,lags,truth=zip(*g["queries"]); qt=g["t"][list(qidx)]
    past=(wt[None]<qt[:,None])
    visible=past & ((np.arange(len(wt))[None]+16)>=past.sum(1)[:,None])
    d=lambda a:torch.as_tensor(np.asarray(a),device="cuda")
    h,y=net.reader.within_events(net.front,token[w])
    rc,oc,*_=net.reader.across_events(h,y,g["q"][list(qidx)],d(wt),d(kinds).long(),d(visible),d(qt),d(lags))
    predictions=[bits(oc[k]) if not lag else int(rc[k].argmax()) for k,lag in enumerate(lags)]
    tags=dict(src=g["src"],train=g["train"],method=mode,budget=budget,offset=offset)
    rows=[]; events=[]
    for t,lag,v,p in zip(qt,lags,truth,predictions):
        rows.append(dict(**tags,t=int(t),lag=lag,target=v,prediction=p,correct=int(p==v),
                         fn=(v&~p).bit_count() if not lag else 0,fp=(p&~v).bit_count() if not lag else 0))
    for n,(orig,j,kind) in enumerate(sched):
        if kind:
            label=int(g["label"][orig])
            events.append(dict(**tags,ep=int(g["ep"][orig]),trigger=int(g["t"][orig]),capture=int(wt[n]),
                      segment_frame=int(g["f"][j]),target=label,prediction=int(y[n].argmax()),
                      coverage=cell_coverage(g["scores"][j],label)))
    if replay:
        bank=LiveMemory(net,budget,offset)
        checked=0; actual=[]
        lookup={}
        for (i,lag,_),p in zip(g["queries"],predictions):lookup.setdefault(i,[]).append((lag,p))
        index={int(t):i for i,t in enumerate(g["t"])}
        last_time=-100; previous_command=None
        raw_frames=0
        detector=CommandEdge()
        for start,commands in g["raw_segments"]:
            if start-last_time>2: detector=CommandEdge(); previous_command=None
            for f,cmd in enumerate(commands):
                raw_frames+=1
                t=start+f
                i=index.get(t)
                for lag,p in lookup.get(i,[]):
                    r,o=bank.read(g["q"][i:i+1],t,int(lag))
                    actual_pred=bits(o[0]) if not lag else int(r.argmax())
                    assert p==actual_pred,(tags,t,lag,p,actual_pred)
                    checked+=1
                edge=detector.update(cmd)
                close=previous_command is not None and cmd<.5<=previous_command
                previous_command=cmd;last_time=t
                if i is None: assert not edge and f%12!=0
                else: assert edge==g["edge"][i]
                novel=bank.trigger(t,edge,f%12==0,g["scene"][i] if i is not None else None)
                write=bank.clock.tick(t,edge,novel,f==len(commands)-1,close)
                if write is not None:
                    kind,origin=write
                    assert i is not None
                    actual.append((origin,t,kind))
                    bank.bank.write(token[i],t,kind)
        assert actual==[(int(g["t"][i]),int(g["t"][j]),kind) for i,j,kind in sched]
        return rows,events,dict(**tags,checked=checked,raw_frames=raw_frames,writes=len(actual),passed=True)
    return rows,events,None


def summarize(df):
    summaries=[]
    for src,part in [*df.groupby("src"),("ALL",df)]:
        p=part[part.lag==0]
        row=dict(src=src,progress_correct=int(p.correct.sum()),progress_n=len(p),
                 wrong_mean=(p.fn+p.fp).mean(),fn=int(p.fn.sum()),fp=int(p.fp.sum()))
        for lag in LAGS:
            r=part[part.lag==lag];row[f"correct{lag}"]=int(r.correct.sum());row[f"n{lag}"]=len(r)
        summaries.append(row)
    return summaries


def bench(net,budget):
    b=TypedBank("cuda",budget)
    for j in range(16):b.write(torch.randn(budget,128,device="cuda"),j*90,j%2)
    q=torch.ones(1,128,device="cuda");now=torch.tensor([1500],device="cuda");lag=now*0+200
    samples=[]
    for i in range(120):
        torch.cuda.synchronize();start=time.perf_counter()
        net.reader.read_bank(net.front,b,q,now,lag);torch.cuda.synchronize()
        if i>=20:samples.append((time.perf_counter()-start)*1000)
    return dict(p50=float(np.median(samples)),p95=float(np.percentile(samples,95)),
                total_bytes=b.values.nbytes+b.times.nbytes+b.trigger_bits.nbytes)


@torch.inference_mode()
def main(a):
    torch.manual_seed(431);torch.set_num_threads(2);torch.set_float32_matmul_precision("highest")
    a.out.mkdir(exist_ok=True,parents=True)
    table=pd.read_parquet(a.project/"datasets/b601_real_v1/dataset/data/chunk-000/file-000.parquet")
    commands={int(ep):np.stack(part.sort_values("frame_index").action)[:,-1] for ep,part in table.groupby("episode_index")}
    coarse=FrozenStage3(a.weights,a.stage2)
    data=load_sources(coarse,a.cache,"attention",commands)
    timing=[];ev=[];selection=[]
    for offset in (0,15,24):
        subset=[]
        for g in data:
            if g["train"]:
                rows,events,_=evaluate(coarse,g,"attention",104,offset)
                timing+=rows;ev+=events;subset+=rows
        stats=pd.DataFrame(subset).groupby(["src","lag"]).correct.mean().unstack()
        selection.append((float(stats[0].mean()),float(stats[list(LAGS)].mean().mean()),-offset))
    chosen=-max(selection)[2]
    lock=dict(offset=chosen,rule="training-source macro exact progress, then macro recall, then earliest",
              candidates=[dict(offset=-n,train_progress=p,train_recall=r) for p,r,n in selection])
    (a.out/"timing_lock.json").write_text(json.dumps(lock,indent=2))
    for mode,net,gs in [("attention",coarse,data),("native",(native:=FrozenStage3(a.weights,a.stage2,"native_main")),load_sources(native,a.cache,"native",commands))]:
        for offset in (0,15,24):
            for g in gs:
                if not g["train"]:
                    rows,events,_=evaluate(net,g,mode,104,offset)
                    timing+=rows;ev+=events
    pd.DataFrame(ev).to_csv(a.out/"timing_events.csv",index=False)
    pd.DataFrame(timing).to_csv(a.out/"timing_queries.csv",index=False)
    print("timing comparison complete; selected",chosen,flush=True)
    rows=[];summaries=[];checks=[]
    for mode in ("attention","uniform"):
        gs=data if mode=="attention" else load_sources(coarse,a.cache,mode,commands)
        for budget in (104,32,16,8):
            result=[]
            for g in gs:
                if not g["train"]:
                    r,_,check=evaluate(coarse,g,mode,budget,chosen,True)
                    result+=r;checks.append(check)
            cost=bench(coarse,budget)
            rows+=result
            summaries.extend(dict(method=mode,budget=budget,**cost,**s) for s in summarize(pd.DataFrame(result)))
            print(mode,budget,flush=True)
    pd.DataFrame(rows).to_csv(a.out/"compression_queries.csv",index=False)
    pd.DataFrame(summaries).to_csv(a.out/"compression_summary.csv",index=False)
    (a.out/"replay.json").write_text(json.dumps(checks,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weights","stage2","cache","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--project",type=Path,default=Path.cwd())
    main(p.parse_args())
