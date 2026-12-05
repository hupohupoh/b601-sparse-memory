"""Audit actual synchronized pixels, selected front patches and landmark metrics at frozen weights."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image,ImageDraw,ImageFont
from extract_visual import cv2
from stage3_runtime import FrozenStage3
from diagnose_visual import score_map


@torch.inference_mode()
def main(a):
    t=pd.read_csv(a.out/"timing_events.csv")
    case=t[(~t.train)&(((t.method=="attention") & t.trigger.isin([806,671]))|((t.method=="native")&(t.trigger==237)))]
    assert len(case)==9
    db=a.project/"datasets/b601_real_v1/dataset"
    meta=pd.read_parquet(db/"meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    caps={c:cv2.VideoCapture(str(db/f"videos/observation.images.{c}/chunk-000/file-000.mp4")) for c in ("front","wrist")}
    sheet=Image.new("RGB",(1260,804),"white")
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",14)
    canvas=ImageDraw.Draw(sheet)
    def name(k): return "ABC"[k//3]+str(k%3+1)
    for _,r in case.iterrows():
        row=[806,671,237].index(r.trigger); col=[0,15,24].index(r.offset)
        x,y=col*420,row*268
        canvas.text((x+3,y+2),f'{r.method}   t={r.trigger} +{r.offset}    {name(r.target)} -> {name(r.prediction)}',font=font,fill="black")
        with np.load(a.cache/f"ep{r.ep:03}.npz") as d:
            i=np.flatnonzero(d["frames"]==r.segment_frame).item()
            s=d["score" if r.method=="attention" else "native"][i,0]
        grid=round(len(s)**.5);step=720/grid
        for c,cap in caps.items():
            start=round(meta.loc[r.ep,f"videos/observation.images.{c}/from_timestamp"]*30)
            assert cap.set(1,start+r.segment_frame)
            ok,img=cap.read();assert ok
            rgb=Image.fromarray(cv2.cvtColor(img[:,280:1000],cv2.COLOR_BGR2RGB))
            if c=="front":
                draw=ImageDraw.Draw(rgb,"RGBA")
                for j in np.argsort(-s,kind="stable")[:round(len(s)*.203125)]:
                    u,v=j%grid*step,j//grid*step
                    draw.rectangle((u,v,u+step-1,v+step-1),fill=(30,200,255,25),outline=(20,205,245,195))
                u=[161,174,187][r.target%3]*4-280; v=[70,83,96][r.target//3]*4
                draw.rectangle((u-24,v-24,u+24,v+24),outline=(255,180,0,255),width=3)
                rgb=rgb.crop((175,145,625,595))
            sheet.paste(rgb.resize((210,210)),(x+(210 if c=="wrist" else 0),y+26))
        canvas.text((x+5,y+240),f"Front goal coverage {r.coverage:.1%}              wrist",font=font,fill="black")
    sheet.save(a.out/"timing_cases.jpg",quality=94)
    case.to_csv(a.out/"timing_cases.csv",index=False)
    for cap in caps.values():cap.release()
    lm=pd.read_csv(Path(__file__).with_name("front_landmarks.csv")).set_index("episode")
    boxes=pd.read_csv(Path(__file__).with_name("front_boxes.csv")).set_index("episode")
    net=FrozenStage3(a.weights,a.stage2,"native_main")
    rows=[]
    for ep,b in boxes.iterrows():
        with np.load(a.cache/f"ep{ep:03}.npz") as d:
            tok,_,_=net.encode(d,"native")
            pred=net.front.location(net.front.pool(tok)).cpu().numpy()*[1280,720]
            truth=lm.loc[ep].to_numpy().reshape(4,2)[[0,2,3]]
            goal=([161,174,187][int(d["label"])%3],[70,83,96][int(d["label"])//3])
            for k,f in enumerate(d["diag"]):
                j=np.flatnonzero(d["frames"]==f).item()
                m=score_map(d["native"][j,0],False,np.fromstring(b.iloc[k],sep=" "),truth[k],goal)
                rows.append(dict(src=str(d["src"]),ep=ep,f=int(f),geometry_px=np.linalg.norm(pred[j]-4*truth[k]),
                                 area=m["area_coverage"],landmark_hit=m["point_hit"],goal_hit=m["goal_hit"] if k==2 else np.nan))
    pd.DataFrame(rows).to_csv(a.out/"native_reference.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("cache","weights","stage2","project","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
