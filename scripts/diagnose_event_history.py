"""Three ordered, inference-only diagnostics on the original held-out progress queries."""
import argparse
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from train_visual import assemble, setup
from visual_bank import EventBank, VisualReader


def load_arm(path, weights, arm, stats):
    mode = "native" if arm == "native_main" else "attention"
    groups = assemble(sorted(path.glob("ep*.npz")), mode, stats)
    config = json.loads((weights / f"{arm}.json").read_text())
    net = VisualReader(True, True).cuda().eval().requires_grad_(False)
    net.load_state_dict(torch.load(weights / f"{arm}.pt", weights_only=True))
    held = []
    for group in groups:
        if group["train"]:
            continue
        setup(group, config["threshold"])
        assert len(group["writes"]) == config["writes"][group["src"]]
        features = group.pop("x")
        group["tokens"] = net.fusion(*features)
        held.append(group)
    return net, held


def identify(net, tokens):
    return net.identify(net.pool(tokens.float()))


def cells(xs):
    return " ".join(str(int(x)) for x in sorted(xs))


def score(out, arm, group, i, history, reader, pred, truth, timestamps):
    missing, extra = truth-pred, pred-truth
    out.append(dict(arm=arm, src=group["src"], t=int(group["t"][i]), history=history, reader=reader,
                    events=len(timestamps), timestamps=cells(timestamps), expected=cells(truth),
                    predicted=cells(pred), missing=cells(missing), extra=cells(extra),
                    fn=len(missing), fp=len(extra), wrong=len(missing)+len(extra), exact=int(pred==truth)))


def replay(phase, arm, net, group, rows):
    bank = EventBank("cuda")
    # Sidecar for diagnostic filtering only. The production bank contains visual values and times.
    archive = {}
    edge_times = set()
    writes = set(group["writes"])
    queries = {q[0]:set(np.flatnonzero(q[3])) for q in group["queries"] if q[1]==0}
    for i, raw_t in enumerate(group["t"]):
        t = int(raw_t)
        token = group["tokens"][i]
        if phase >= 2 and i in queries:
            present = {int(ts):bank.values[j] for j,ts in enumerate(bank.times.tolist()) if ts>=0}
            release = {ts:v for ts,v in present.items() if ts in edge_times}
            histories = {"surviving_release":release} if phase==2 else {
                "full_release":archive, "surviving_release":release, "all_surviving":present}
            for name, h in histories.items():
                assert h and max(h)<t
                times = sorted(h)
                values = torch.stack([h[ts] for ts in times])
                pred = set(identify(net,values).argmax(-1).tolist())
                score(rows,arm,group,i,name,"event_union",pred,queries[i],times)
                if phase==3:
                    device = token.device
                    ctx = net.context(net.pool(token[None]),values[None],torch.tensor([times],device=device),
                                      torch.tensor([t],device=device),torch.tensor([0],device=device),
                                      torch.tensor([True],device=device))
                    pred = set(torch.where(net.progress(ctx)[0]>0)[0].tolist())
                    score(rows,arm,group,i,name,"frozen_progress",pred,queries[i],times)
        if i not in writes:
            continue
        j = bank.cursor
        bank.write(token,t)
        if not group["edge"][i]:
            continue
        edge_times.add(t)
        if phase==1:
            pre,post = identify(net,token[None])[0],identify(net,bank.values[j:j+1])[0]
            rows.append(dict(arm=arm,src=group["src"],t=t,target=int(group["y"][i]),
                             before=int(pre.argmax()),after=int(post.argmax()),slot=j,
                             max_token_diff=float((token-bank.values[j].float()).abs().max()),
                             max_logit_diff=float((pre-post).abs().max())))
        elif phase==3:
            archive[t] = bank.values[j].clone()


def main(a):
    torch.set_float32_matmul_precision("high")
    with np.load(a.weights/"channel_stats.npz") as s:
        stats={k:[s[f"{k}_{i}"] for i in range(2)] for k in ("geo","deep")}
    arms={arm:load_arm(a.cache,a.weights,arm,stats) for arm in ("main","native_main")}
    a.out.mkdir(exist_ok=True,parents=True)
    for phase,name in enumerate(("single_event","reconstruct","attribution"),start=1):
        rows=[]
        for arm,(net,groups) in arms.items():
            for group in groups:
                replay(phase,arm,net,group,rows)
        data=pd.DataFrame(rows)
        assert len(data)=={1:36,2:32,3:192}[phase]
        data.to_csv(a.out/f"{name}.csv",index=False)
        print(name,len(data),flush=True)
    summary={arm:hashlib.sha256((a.weights/f"{arm}.pt").read_bytes()).hexdigest() for arm in arms}
    (a.out/"checkpoint_sha256.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("weights","cache","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    with torch.inference_mode(): main(args)

