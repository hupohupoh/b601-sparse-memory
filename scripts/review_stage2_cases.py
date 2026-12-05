"""Render synchronized release-frame evidence and measure nominal-cell coverage (front camera)."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

CASES=[("main",806,5,2),("main",671,5,2),("native_main",237,1,7)]


def cell_name(cell):
    return "ABC"[cell//3]+str(cell%3+1)


def box(cell):
    x=[161,174,187][cell%3]*4-280
    y=[70,83,96][cell//3]*4
    return x-24,y-24,x+24,y+24


def main(a):
    dataset=a.project/"datasets/b601_real_v1/dataset"
    episodes=pd.read_parquet(dataset/"meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    videos={c:cv2.VideoCapture(str(dataset/f"videos/observation.images.{c}/chunk-000/file-000.mp4")) for c in ("front","wrist")}
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    sheet=Image.new("RGB",(1200,3*435),(250,250,248))
    draws=ImageDraw.Draw(sheet)
    rows=[]
    for r,(arm,t,target,wrong) in enumerate(CASES):
        seen=[]
        for p in sorted(a.cache.glob("ep*.npz")):
            with np.load(p) as d:
                if str(d["split"])=="train" or int(d["label"])!=target: continue
                loc=np.flatnonzero((d["frames"]+d["start"]==t)&d["edges"])
                if len(loc):
                    i=loc.item()
                    f=int(d["frames"][i])
                    ep=int(p.stem[2:])
                    seen.append(ep)
                    scores=d["score"][i] if arm=="main" else d["native"][i]
                    for j,cam in enumerate(videos):
                        cap=videos[cam]
                        offset=round(episodes.loc[ep,f"videos/observation.images.{cam}/from_timestamp"]*30)
                        assert cap.set(1,offset+f)
                        ok,img=cap.read()
                        assert ok
                        rgb=Image.fromarray(cv2.cvtColor(img[:,280:1000],cv2.COLOR_BGR2RGB))
                        over=rgb.copy()
                        draw=ImageDraw.Draw(over,"RGBA")
                        side=round(scores.shape[-1]**.5)
                        step=720/side
                        inds=np.argsort(-scores[j],kind="stable")[:13 if side==8 else 208]
                        bounds=[]
                        for k in inds:
                            x,y=k%side*step,k//side*step
                            bounds.append((x,y,x+step,y+step))
                            draw.rectangle((x,y,x+step-1,y+step-1),fill=(20,180,255,45),outline=(48,210,255,210),width=1)
                        if cam=="front":
                            for name,label,col in [("target",target,"#ffcc3e"),("old_prediction",wrong,"#ef5476")]:
                                x1,y1,x2,y2=box(label)
                                fraction=sum(max(0,min(x2,xr)-max(x1,xl))*max(0,min(y2,yr)-max(y1,yl))
                                             for xl,yl,xr,yr in bounds)/((x2-x1)*(y2-y1))
                                rows.append(dict(arm=arm,src=str(d["src"]),t=t,ep=ep,frame=f,region=name,
                                                 cell=cell_name(label),coverage=fraction))
                                draw.rectangle((x1,y1,x2,y2),outline=col,width=4)
                            sheet.paste(rgb.resize((400,400)),(0,r*435+30))
                        sheet.paste(over.resize((400,400)),((1+j)*400,r*435+30))
                    draws.text((5,r*435+5),f"{arm}   ep {ep}   source frame {t}   {cell_name(target)} -> {cell_name(wrong)}",font=font,fill="black")
                    draws.text((405,r*435+5),"Front selection | yellow: goal, pink: predicted",font=font,fill="black")
                    draws.text((805,r*435+5),"Wrist selection",font=font,fill="black")
        assert len(seen)==1
    a.out.mkdir(exist_ok=True,parents=True)
    sheet.save(a.out/"error_cases.jpg",quality=92)
    pd.DataFrame(rows).to_csv(a.out/"case_coverage.csv",index=False)
    for cap in videos.values(): cap.release()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("cache","project","out"): p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())

