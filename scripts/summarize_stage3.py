"""Make operating-point selection explicit and render accuracy against exact persistent bytes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(out):
    df=pd.read_csv(out/"compression_summary.csv")
    att=df[(df.method=="attention")&(df.src=="ALL")].set_index("budget")
    ref=att.loc[104]
    def passes(row):
        return (row.progress_correct>=ref.progress_correct-1 and all(
            row[f"correct{k}"]/row[f"n{k}"]>=ref[f"correct{k}"]/ref[f"n{k}"]-.05 for k in (200,500,1000)))
    budget=min(k for k,row in att.iterrows() if passes(row))
    offset=json.loads((out/"timing_lock.json").read_text())["offset"]
    (out/"deploy.json").write_text(json.dumps(dict(arm="main",sampling="attention",budget=int(budget),offset=offset,
        rule="At most one fewer exact set and at most five percentage points lower at each lag (pooled held-out queries)."),indent=2))
    rows=[]
    timing=pd.read_csv(out/"timing_queries.csv")
    events=pd.read_csv(out/"timing_events.csv")
    for (method,delta),g in timing[~timing.train].groupby(["method","offset"]):
        for src,part in [*g.groupby("src"),("ALL",g)]:
            e=events[(~events.train)&(events.method==method)&(events.offset==delta)]
            if src!="ALL":e=e[e.src==src]
            p=part[part.lag==0]
            row=dict(method=method,offset=delta,src=src,event_correct=int((e.prediction==e.target).sum()),event_n=len(e),
                     exact=int(p.correct.sum()),progress_n=len(p),wrong_mean=(p.fp+p.fn).mean(),fn=p.fn.sum(),fp=p.fp.sum())
            for k in (200,500,1000):
                r=part[part.lag==k];row[f"correct{k}"]=r.correct.sum();row[f"n{k}"]=len(r)
            rows.append(row)
    timing_table=pd.DataFrame(rows)
    timing_table.to_csv(out/"timing_summary.csv",index=False)
    summary=dict(timing_selection=json.loads((out/"timing_lock.json").read_text()),
                 recommendation=json.loads((out/"deploy.json").read_text()),
                 timing=json.loads(timing_table.to_json(orient="records")),
                 compression=json.loads(df.to_json(orient="records")))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    fig,ax=plt.subplots(1,2,figsize=(10.4,4.5),sharey=True)
    for axis,method in zip(ax,("attention","uniform")):
        g=df[(df.src=="ALL")&(df.method==method)].sort_values("budget")
        xx=g.total_bytes/1024
        for num,den,name in [("progress_correct","progress_n","Exact progress")]+[(f"correct{k}",f"n{k}",f"Recall {k} frames") for k in (200,500,1000)]:
            axis.plot(xx,g[num]/g[den]*100,marker="o",label=name)
        axis.set(xscale="log",xlabel="Persistent bank size (KiB)",title=method.capitalize(),xticks=xx,
                 xticklabels=[f"{n:.1f}" for n in xx],ylim=(-3,104))
        axis.minorticks_off();axis.grid(alpha=.2)
        if method=="attention":
            pos=att.loc[budget,"total_bytes"]/1024
            axis.axvline(pos,ls=":",color="#555555")
            axis.text(pos,8,f" {budget} tokens",fontsize=9)
    ax[0].set_ylabel("Accuracy (%)")
    ax[1].legend(loc="upper right",frameon=False,fontsize=9)
    fig.tight_layout()
    fig.savefig(out/"compression_curve.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);main(p.parse_args().out)
