"""Secondary PCA baseline on new features and identical online write decisions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from evaluate import encode_int8, project
from train_visual import assemble, setup
from visual_bank import CAPACITY


def main(a):
    paths=sorted(a.cache.glob("ep*.npz"))
    bundle=np.load(a.out/"channel_stats.npz")
    groups=assemble(paths,"attention",{k:[bundle[f"{k}_{j}"] for j in range(2)] for k in ("geo","deep")})
    threshold=np.quantile(np.concatenate([g["novel"][np.isfinite(g["novel"])] for g in groups if g["train"]]),.85)
    X=[]; train=[]; edge=[]; labels=[]
    for g in groups:
        setup(g,threshold)
        pooled=[v.float().reshape(len(v),2,52,-1).mean(2).flatten(1).cpu().numpy() for v in g["x"][:2]]
        X.append(np.concatenate(pooled,1))
        train.extend([g["train"]]*len(g["y"]))
        edge.extend(g["edge"])
        labels.extend(g["y"])
    train=np.array(train)
    z=project(np.concatenate(X),train,64)
    codes,scales=encode_int8(z)
    quant=codes.astype(np.float32)*scales[:,None]
    use=train & np.array(edge)
    x=quant[use]
    y=np.eye(9)[np.array(labels)[use]]
    mu,sd=x.mean(0),np.maximum(x.std(0),1e-5)
    v=(x-mu)/sd
    w=np.linalg.solve(v.T@v+.05*len(v)*np.eye(v.shape[1]),v.T@(y-y.mean(0)))
    def read(c,s):
        return (((c.astype(np.float32)*s[:,None]-mu)/sd)@w+y.mean(0)).argmax(-1)
    rows=[]
    offset=0
    for g in groups:
        if not g["train"]:
            bank=np.zeros(CAPACITY,dtype=[("t","<i4"),("vec","i1",64),("scale","<f2")])
            bank["t"]=-1
            cur=0
            queries={}
            for q in g["queries"]: queries.setdefault(q[0],[]).append(q)
            for i,t in enumerate(g["t"]):
                for _,lag,y_true,bits in queries.get(i,[]):
                    ok=(bank["t"]>=0)&(bank["t"]<=t-lag)
                    ready=bank[ok]
                    ids=read(ready["vec"],ready["scale"])
                    if lag:
                        correct=len(ids)>0 and ids[np.argmax(ready["t"])]==y_true
                    else:
                        occupied=np.zeros(9,bool)
                        occupied[ids]=True
                        correct=np.array_equal(occupied,bits)
                    rows.append(dict(src=g["src"],time=t,metric=f"recall{lag}" if lag else "progress",value=int(correct)))
                if i in g["writes"]:
                    bank[cur]=(t,codes[offset+i],scales[offset+i])
                    cur=(cur+1)%CAPACITY
        offset+=len(g["y"])
    pd.DataFrame(rows).to_csv(a.out/"matched_pca.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())

