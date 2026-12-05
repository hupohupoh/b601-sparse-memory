"""Blind payload and event-only audits using the saved checkpoint; no updates to model or thresholds."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_visual import assemble, setup, run_group, tensor
from visual_bank import VisualReader


def main(a):
    paths=sorted(a.cache.glob("ep*.npz"))
    stats=np.load(a.out/"channel_stats.npz")
    groups=assemble(paths,"attention",{k:[stats[f"{k}_{i}"] for i in range(2)] for k in ("geo","deep")})
    cfg=json.loads((a.out/"main.json").read_text())
    net=VisualReader(True,True).cuda().eval()
    net.load_state_dict(torch.load(a.out/"main.pt",weights_only=True))
    context=net.context
    rows=[]
    for g in groups:
        setup(g,cfg["threshold"])
        net.context=context
        for mode in (["normal"] if g["train"] else ["normal","zero_payload"]):
            if mode=="zero_payload":
                net.context=lambda q,v,ts,now,lag,pr:context(q,torch.zeros_like(v),ts,now,lag,pr)
            _,rec=run_group(net,g,None,None)
            rows.extend(dict(r,mode=mode,train=g["train"]) for r in rec)
        # Diagnose whether current-step features alone identify a placement at a command edge.
        edges=np.flatnonzero(g["edge"])
        if len(edges):
            pool=net.pool(net.fusion(*(v[edges] for v in g["x"])))
            pred=net.identify(pool).argmax(1)
            rows.extend(dict(src=g["src"],time=int(g["t"][i]),metric="edge_identification",value=int(p==g["y"][i]),
                             mode="normal",train=g["train"]) for i,p in zip(edges,pred.tolist()))
    pd.DataFrame(rows).to_csv(a.out/"audit.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    with torch.inference_mode(): main(p.parse_args())

