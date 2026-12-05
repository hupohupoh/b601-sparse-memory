"""Zero-training audit of new synchronized B601 RGB captures; no labels passed to the memory."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from extract_visual import NativeReader,cv2
from stage3_runtime import FrozenStage3,LiveMemory,pack
from stream_visual import CommandEdge

CELLS=tuple(letter+str(i) for letter in "ABC" for i in (1,2,3))


def score_events(src,annotations,predictions):
    """Tie annotations to release edges, independently of the eventual image capture time."""
    remaining=list(predictions); rows=[]
    for ann in sorted(annotations,key=lambda e:e["t"]):
        label=ann["landed"]
        if label is not None and label not in CELLS: raise ValueError(label)
        matches=[p for p in remaining if -2<=p["trigger"]-ann["t"]<=25]
        pred=min(matches,key=lambda p:abs(p["trigger"]-ann["t"])) if matches else {}
        if pred: remaining.remove(pred)
        actual=pred.get("place")
        rows.append(dict(src=src,annotated_t=ann["t"],expected=label,**pred,matched=bool(pred),
                         correct=int(actual==label),fp=int(actual is not None and actual!=label),
                         fn=int(label is not None and actual!=label)))
    rows.extend(dict(src=src,annotated_t=None,expected=None,**p,matched=False,correct=0,fp=1,fn=0) for p in remaining)
    return rows


def run_source(manifest_dir,source,net,reader,config):
    mem=LiveMemory(net,config["budget"],config["offset"])
    detector=CommandEdge()
    last_t=None;last_cmd=None
    by_time={q["t"]:q["occupied"] for q in source.get("audits",[])}
    if len(by_time)!=len(source.get("audits",[])): raise ValueError("Duplicate audit timestamp")
    events=[];progress=[];queried=set()
    for seg in source["segments"]:
        start=int(seg["start"]);length=int(seg["length"])
        if length<=0 or (last_t is not None and start<=last_t): raise ValueError("Overlapping or empty segment")
        csv_path=manifest_dir/seg["commands"]
        cmd=pd.read_csv(csv_path)["command"].to_numpy()
        if len(cmd)!=length or not np.isfinite(cmd).all(): raise ValueError(f"Invalid commands: {csv_path}")
        if last_t is None or start-last_t>2:
            detector=CommandEdge();last_cmd=None
        caps={c:cv2.VideoCapture(str(manifest_dir/seg[c])) for c in ("front","wrist")}
        try:
            for cap in caps.values():
                if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-30)>.1:
                    raise ValueError("Expected synchronized 30 FPS recordings")
                if not cap.set(1,seg.get("video_start",0)): raise ValueError("Could not seek video")
            for f,command in enumerate(cmd):
                t=start+f; tick=f%12==0; end=f==length-1
                edge=detector.update(command)
                close=last_cmd is not None and command<.5<=last_cmd
                last_cmd=command;last_t=t
                if not all(cap.grab() for cap in caps.values()): raise ValueError(f"Missing image at {t}")
                due=mem.clock.pending is not None and (end or t>=mem.clock.pending+mem.clock.offset)
                need=tick or edge or due or t in by_time
                novel=False
                if need:
                    rgb={}
                    for c,cap in caps.items():
                        ok,img=cap.retrieve()
                        if not ok or img.shape!=(720,1280,3):raise ValueError(f"Expected 1280x720 RGB source {c} at {t}")
                        rgb[c]=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)[None]
                    features=reader.read(rgb)
                    token,xy,scene=net.encode(features,net.mode)
                    q=net.front.pool(token)
                    if t in by_time:
                        _,occ=mem.read(q,t,0)
                        pred={CELLS[i] for i,val in enumerate(occ[0].tolist()) if val>.5}
                        truth=set(by_time[t])
                        if not truth.issubset(CELLS): raise ValueError(truth)
                        queried.add(t)
                        progress.append(dict(src=source["id"],t=t,expected=" ".join(sorted(truth)),
                            predicted=" ".join(sorted(pred)),fp=len(pred-truth),fn=len(truth-pred),exact=int(truth==pred)))
                    novel=mem.trigger(t,edge,tick,scene[0])
                write=mem.clock.tick(t,edge,novel,end,close)
                if write:
                    kind,origin=write
                    payload=pack(token,xy,config["budget"])
                    mem.bank.write(payload[0],t,kind)
                    if kind:
                        _,scores=net.reader.within_events(net.front,payload)
                        events.append(dict(trigger=origin,capture=t,place=CELLS[int(scores.argmax())]))
        finally:
            for cap in caps.values():cap.release()
    if queried!=set(by_time):raise ValueError("Audit query outside recording")
    return events,progress


@torch.inference_mode()
def main(a):
    cfg=json.loads(a.config.read_text(encoding="utf-8-sig"))
    manifest=json.loads(a.manifest.read_text(encoding="utf-8-sig"))
    if manifest["fps"]!=30: raise ValueError("Source-frame lags require 30 Hz")
    if (cfg["arm"],cfg["sampling"])!=("main","attention") or cfg["budget"] not in (104,32,16,8) or cfg["offset"]<0:
        raise ValueError("Expected a coarse attention configuration with a supported budget and nonnegative offset")
    source_ids=[s["id"] for s in manifest["sources"]]
    if not source_ids or len(set(source_ids))!=len(source_ids):
        raise ValueError("Provide distinct source IDs, one per continuous memory session")
    for source in manifest["sources"]:
        segments=source["segments"]
        if not segments: raise ValueError("Source has no segments")
        times=[e["t"] for e in source.get("events",[])]
        if len(set(times))!=len(times) or any(not any(s["start"]<=t<s["start"]+s["length"] for s in segments) for t in times):
            raise ValueError("Event annotations need distinct timestamps within recorded segments")
    torch.set_num_threads(2);torch.set_float32_matmul_precision("highest");cv2.setNumThreads(1)
    reader=NativeReader(a.checkpoint.resolve(),a.project.resolve())
    net=FrozenStage3(a.weights,a.reader_weights)
    a.out.mkdir(exist_ok=True,parents=True)
    events=[];progress=[];recognition=[]
    for source in manifest["sources"]:
        predictions,queries=run_source(a.manifest.parent,source,net,reader,cfg)
        events.extend(dict(src=source["id"],**p) for p in predictions);progress+=queries
        if "events" in source:recognition+=score_events(source["id"],source["events"],predictions)
    def write(name,rows,columns):
        with (a.out/name).open("w",newline="",encoding="utf8") as out:
            writer=csv.DictWriter(out,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    write("events.csv",events,["src","trigger","capture","place"])
    write("event_audit.csv",recognition,["src","annotated_t","expected","trigger","capture","place","matched","correct","fp","fn"])
    write("progress_audit.csv",progress,["src","t","expected","predicted","fp","fn","exact"])
    report=dict(configuration=cfg,event_predictions=len(events),event_audit_rows=len(recognition),
                event_correct=sum(r["correct"] for r in recognition),event_fp=sum(r["fp"] for r in recognition),
                event_fn=sum(r["fn"] for r in recognition),progress_n=len(progress),
                progress_exact=sum(r["exact"] for r in progress),progress_fp=sum(r["fp"] for r in progress),
                progress_fn=sum(r["fn"] for r in progress))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("manifest","checkpoint","project","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--config",type=Path,default=Path(__file__).resolve().parent.parent/"results/stage3/deploy.json")
    results_dir=Path(__file__).resolve().parent.parent/"results"
    p.add_argument("--weights",type=Path,default=results_dir/"visual_bank")
    p.add_argument("--reader-weights",type=Path,default=results_dir/"stage2")
    main(p.parse_args())
