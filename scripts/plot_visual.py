"""Render neutral-prompt maps in model coordinates, with actual selected token contours."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image


def spatial(cache,out):
    ep=44
    boxes=pd.read_csv(Path(__file__).with_name("front_boxes.csv")).set_index("episode").loc[ep]
    fig,axes=plt.subplots(3,3,figsize=(8.8,8.5))
    with np.load(cache/"ep044.npz") as d:
        for k,f in enumerate(d["diag"]):
            j=np.flatnonzero(d["frames"]==f)[0]
            img=Image.open(cache/f"example_{k}.jpg")
            crop=img.crop((280,0,1000,720)).resize((320,320))
            pad=Image.new("RGB",(320,320))
            pad.paste(img.resize((320,180)),(0,140))
            box=np.fromstring(boxes.iloc[k],sep=" ")
            for col,(ax,background,s,side) in enumerate(zip(axes[k],[pad,crop,crop],
                      [d["before"][k,0],d["score"][j,0],d["native"][j,0]],[8,8,32])):
                ax.imshow(background,extent=(0,320,320,0))
                # Percentile rank rather than magnitudes makes different grid resolutions legible.
                rank=s.argsort().argsort().reshape(side,side)/(len(s)-1)
                ax.imshow(rank,cmap="magma",alpha=.38,extent=(0,320,320,0),vmin=0,vmax=1,interpolation="nearest")
                n=13 if side==8 else 208
                for ix in np.argsort(-s,kind="stable")[:n]:
                    step=320/side
                    ax.add_patch(Rectangle((ix%side*step,ix//side*step),step,step,fill=False,ec="#69e9fb",lw=.42))
                x1,y1,x2,y2=box
                if col==0: y1,y2=y1+140,y2+140
                else: x1,y1,x2,y2=(np.array([x1-70,y1,x2-70,y2])*320/180)
                ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec="#fdce44",lw=1.4))
                ax.set(xticks=[],yticks=[])
                if k==0: ax.set_title(["Padded / 8 x 8","Square crop / 8 x 8","Square crop / native 32 x 32"][col],fontsize=10)
            axes[k,0].set_ylabel(["Close","Carry","Open"][k])
    fig.suptitle("SmolVLA text-to-vision selection | held-out demonstration 44")
    fig.text(.5,.013,"Cyan = top 20.3%   |   Yellow = annotated end-effector box   |   Heat = within-frame attention rank",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.97))
    fig.savefig(out/"attention_comparison.png",dpi=160)
    plt.close(fig)


def outcomes(out):
    legacy=out.parent
    names={"current":"Current only","final":"Final only","uniform":"Uniform fusion","main":"Attention fusion",
           "native_main":"Native-ranked fusion"}
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1.4,1]})
    for arm,name in names.items():
        d=pd.read_csv(out/f"{arm}.csv").groupby("metric").value.mean()
        axes[0].plot([200,500,1000],[100*d[f"recall{lag}"] for lag in (200,500,1000)],marker="o",label=name)
        axes[1].barh(name,d.geometry_px,color=axes[0].lines[-1].get_color())
    old=pd.read_csv(legacy/"recall.csv").query("model=='visual_vector_slots9'").groupby("lag")[["n","correct"]].sum()
    axes[0].plot(old.index,100*old.correct/old.n,ls="--",color="gray",label="Legacy PCA (annotated write)")
    axes[0].set(xticks=[200,500,1000],ylim=(0,100),xlabel="Delay (source frames)",ylabel="Correct recall (%)")
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].set_xlabel("Mean localization error (native image px)")
    fig.tight_layout()
    fig.savefig(out/"outcomes.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    spatial(a.cache,a.out)
    outcomes(a.out)

