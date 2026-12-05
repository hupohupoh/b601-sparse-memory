"""Verify online replay on held-out streams and measure one actual RGB-to-bank write."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from extract_visual import NativeReader, cv2
from stream_visual import CommandEdge, StreamingMemory
from train_visual import LAGS, sample_tokens


def main(a):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    mem=StreamingMemory(a.out)
    release=Path("datasets/b601_real_v1")
    table=pd.read_parquet(release/"dataset/data/chunk-000/file-000.parquet")
    src=None
    rows=[]
    for path in sorted(a.cache.glob("ep*.npz")):
        with np.load(path) as d:
            if str(d["split"])=="train":
                continue
            if str(d["src"])!=src:
                mem.reset()
                truth=[]
                src=str(d["src"])
                last=-100
            ep=int(path.stem[2:])
            cmd=np.stack(table[table.episode_index==ep].sort_values("frame_index").action)[:,-1]
            x,scene=sample_tokens(d,mem.mode,mem.stats)
            ids={f:i for i,f in enumerate(d["frames"])}
            for f,value in enumerate(cmd):
                t=int(d["start"])+f
                if t-last>2: mem.command=CommandEdge()
                last=t
                edge=mem.command.update(value)
                if f not in ids:
                    assert not edge
                    continue
                i=ids[f]
                assert bool(d["edges"][i])==edge
                past={lag:[cell for ts,cell in truth if ts<=t-lag] for lag in LAGS}
                lags=[lag for lag,cells in past.items() if cells and f%12==0]
                opened=f==d["diag"][-1]
                prog=opened and bool(truth)
                out=mem.observe([torch.from_numpy(v[i:i+1]).cuda() for v in x],scene[i],t,edge,f%12==0,lags,prog)
                for lag in lags:
                    rows.append(dict(src=src,time=t,metric=f"recall{lag}",value=int(out[lag]==past[lag][-1])))
                if prog:
                    expected=np.zeros(9,bool)
                    expected[[c for _,c in truth]]=True
                    n=int((expected!=out["progress"]).sum())
                    rows.extend([dict(src=src,time=t,metric="progress",value=int(n==0)),
                                 dict(src=src,time=t,metric="wrong_bits",value=n)])
                if opened: truth.append((t,int(d["label"])))
    df=pd.DataFrame(rows)
    ref=pd.read_csv(a.out/"main.csv")
    both=ref[ref.metric!="geometry_px"].merge(df,on=["src","time","metric"],validate="one_to_one",suffixes=("_batch","_stream"))
    assert len(both)==320 and np.array_equal(both.value_batch,both.value_stream)
    df.to_csv(a.out/"stream_audit.csv",index=False)
    root=Path.cwd()
    ck=root/"outputs/train/smolvla_b601_real_train_20261127T005229Z_333108/checkpoints/005000/pretrained_model"
    reader=NativeReader(ck,root)
    raw=next((root/"datasets/raw/b601_real_v1/episodes").glob("*__seg01_A2"))
    images={c:cv2.cvtColor(cv2.imread(str(raw/"frames"/c/"000000.jpg")),cv2.COLOR_BGR2RGB) for c in ("front","wrist")}
    mem.reset()
    durations=[]
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for i in range(27):
        # Alternate close/open after initial open; time the full read+write path on already-decoded RGB.
        cmd=1. if i%2==0 else 0.
        t=time.perf_counter()
        mem.step(reader,images,i,cmd,visual_tick=True,lags=[200])
        torch.cuda.synchronize()
        if i>=6 and i%2==0: durations.append((time.perf_counter()-t)*1000)
    metrics=dict(rgb_read_write_median_ms=float(np.median(durations)),rgb_read_write_p95_ms=float(np.percentile(durations,95)),
                 rgb_samples=len(durations),peak_allocated_increment=torch.cuda.max_memory_allocated()-base,
                 verified_stream_queries=len(both))
    (a.out/"stream_cost.json").write_text(json.dumps(metrics,indent=2))
    print(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    with torch.inference_mode(): main(p.parse_args())

