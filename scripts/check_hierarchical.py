"""Compare every stage-two prediction with the online packed FIFO on both held-out recordings."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from stream_hierarchical import HierarchicalStream
from train_visual import sample_tokens


@torch.inference_mode()
def verify(a,arm):
    expected=pd.read_csv(a.out/f"{arm}_queries.csv",dtype={"bits":str})
    stream=HierarchicalStream(a.weights,a.out,arm)
    total=0
    for release_only in (False,True):
        stream.release_only=release_only
        ref=expected[expected["mode"]==("release_only" if release_only else "full")]
        lookup={key:rows for key,rows in ref.groupby(["src","t"])}
        src=None
        for path in sorted(a.cache.glob("ep*.npz")):
            with np.load(path) as d:
                if str(d["split"])=="train": continue
                if src!=str(d["src"]): stream.reset()
                src=str(d["src"])
                xx,scene=sample_tokens(d,stream.mode,stream.stats)
                edges=d["edges"]
                for i,f in enumerate(d["frames"]):
                    t=int(d["start"]+f)
                    rows=lookup.get((src,t))
                    lags=[] if rows is None else rows.loc[rows.lag!=0,"lag"].tolist()
                    prog=False if rows is None else (rows.lag==0).any()
                    prediction=stream.observe([torch.from_numpy(v[i:i+1]).cuda() for v in xx],scene[i],t,
                                              bool(edges[i]),f%12==0,lags,prog)
                    if rows is not None:
                        for q in rows.itertuples():
                            if q.lag:
                                assert prediction[q.lag]==q.prediction,(arm,t,q.lag)
                            else:
                                assert "".join(str(int(b)) for b in prediction["progress"])==q.bits
                            total+=1
        assert len(ref)==320
    assert total==640
    bank=stream.bank
    return dict(verified=total,bytes=bank.times.nbytes+bank.values.nbytes+bank.trigger_bits.nbytes,
                trigger_bytes=bank.trigger_bits.nbytes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("cache","weights","out"): p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    torch.set_float32_matmul_precision("high")
    results={arm:verify(a,arm) for arm in ("main","native_main")}
    (a.out/"replay.json").write_text(json.dumps(results,indent=2))
    print(results)

