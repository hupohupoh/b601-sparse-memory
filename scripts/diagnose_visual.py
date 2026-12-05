"""Score matched neutral-prompt attention maps in original image coordinates."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def score_map(score, padded, box, point, goal, actual=False):
    if actual:
        coarse = score.reshape(8,8)
        chosen = np.zeros(64,bool)
        chosen[np.argsort(-score,kind="stable")[:13]]=True
        keep = chosen.reshape(8,8).repeat(4,0).repeat(4,1).ravel()
    else:
        keep = np.zeros(score.size,bool)
        keep[np.argsort(-score,kind="stable")[:round(score.size*.203125)]]=True
    side = round(len(keep)**.5)
    # Annotation coordinates are in 320x180. Model input before = 320x320 with 140 top blank.
    step = (320 if padded else 180)/side
    ox,oy = (0,-140) if padded else (70,0)
    left = ox+np.arange(len(keep))%side*step
    top = oy+np.arange(len(keep))//side*step
    x1,y1,x2,y2 = box
    area = np.maximum(0,np.minimum(left+step,x2)-np.maximum(left,x1))*np.maximum(0,np.minimum(top+step,y2)-np.maximum(top,y1))
    def hit(p):
        return int(np.any(keep & (left<=p[0]) & (p[0]<left+step) & (top<=p[1]) & (p[1]<top+step)))
    return dict(selected=int(keep.sum()),box_hits=int(((area>0)&keep).sum()),area_coverage=area[keep].sum()/((x2-x1)*(y2-y1)),
                point_hit=hit(point),goal_hit=hit(goal),blank=int((keep&(top+step<=0)).sum()))


def main(args):
    here=Path(__file__).parent
    boxes=pd.read_csv(here/"front_boxes.csv").set_index("episode")
    pts=pd.read_csv(here/"front_landmarks.csv").set_index("episode")
    records=[]
    for ep,b in boxes.iterrows():
        with np.load(args.cache/f"ep{ep:03}.npz") as d:
            xy=pts.loc[ep].to_numpy().reshape(4,2)[[0,2,3]]
            goal=([161,174,187][int(d["label"])%3],[70,83,96][int(d["label"])//3])
            for k,f in enumerate(d["diag"]):
                j=np.flatnonzero(d["frames"]==f)[0]
                box=np.fromstring(b.iloc[k],sep=" ")
                for name,score,padded,actual in [
                    ("before8",d["before"][k,0],True,False),("crop8",d["score"][j,0],False,False),
                    ("native_in_selected_parents",d["score"][j,0],False,True),
                    ("native_rollout_global",d["native"][j,0],False,False)]:
                    rec=score_map(score,padded,box,xy[k],goal,actual)
                    if k!=2: rec["goal_hit"]=np.nan
                    records.append(dict(ep=ep,frame=f,method=name,**rec))
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(args.out/"spatial_attention.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())

