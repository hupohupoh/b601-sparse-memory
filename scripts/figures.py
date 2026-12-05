"""Draw the actual patch selections and held-out diagnostic measurements."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image


def draw_attention(cache, out, annotation_dir):
    ep = 44
    boxes = pd.read_csv(annotation_dir / "front_boxes.csv").set_index("episode").loc[ep]
    points = pd.read_csv(annotation_dir / "front_landmarks.csv").set_index("episode").loc[ep].to_numpy().reshape(4, 2)
    with np.load(cache / f"episode_{ep:03d}.npz") as d:
        fig, axes = plt.subplots(3, 6, figsize=(14.7, 7.5))
        for row, (event, k, box_col) in enumerate([("Close", 0, "close_box"), ("Carry", 2, "carry_box"),
                                                  ("Open", 3, "open_box")]):
            f = d["diag"][k]
            frame = np.asarray(Image.open(cache / f"front_{ep}_{f}.jpg").resize((512, 288)))
            canvas = np.zeros((512, 512, 3), np.uint8)
            canvas[224:] = frame
            score = d["attention"][np.flatnonzero(d["frames"] == f)[0], :, 0].astype(float)
            combined = score[1:].mean(0)
            content = combined.copy()
            content[:24] = -np.inf
            for ax, values, title in zip(axes[row], [*score, combined, content],
                                         ["Layer 4", "Layer 8", "Layer 12", "Layer 16", "Mean 8/12/16", "Mean, padding filtered"]):
                ax.imshow(canvas)
                for idx in np.argsort(-values, kind="stable")[:13]:
                    ax.add_patch(Rectangle(((idx % 8)*64-.5, (idx//8)*64-.5), 64, 64,
                                           linewidth=.65, edgecolor="#1dcced", facecolor=(.12,.76,.93,.18)))
                x1, y1, x2, y2 = np.fromstring(boxes[box_col], sep=" ") * 1.6
                ax.add_patch(Rectangle((x1, y1+224), x2-x1, y2-y1, fill=False, lw=1.2, ec="#ffd34d"))
                ax.plot(points[k, 0]*1.6, points[k, 1]*1.6+224, ".", color="#ffcc44", markersize=3)
                ax.set(xticks=[], yticks=[])
                if row == 0:
                    ax.set_title(title, fontsize=10)
            axes[row, 0].set_ylabel(f"{event}   f={f}")
        fig.suptitle("SmolVLA text-to-vision attention on a held-out B601 demonstration", fontsize=15)
        fig.text(.5, .012, "Blue = selected 13/64 front tokens     Yellow = hand-labelled end-effector region and landmark     Black upper area = policy padding",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=[0,.035,1,.96])
        fig.savefig(out / "attention.png", dpi=155)
        plt.close(fig)


def draw_scores(out):
    import json
    summary = json.loads((out / "summary.json").read_text())
    data = pd.read_csv(out / "routing.csv")
    fig, (ax, right) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios":[1,1.35]})
    for kind, color, marker in [("adjacent", "#09877d", "o"), ("displaced", "#3476b8", "^"), ("different", "#ba513e", "s")]:
        v = data[(~data.train) & (data.kind == kind)]
        ax.scatter(np.maximum(1-v.cosine, 1e-8), v.distance_px, c=color, marker=marker, label=kind, alpha=.7, s=30)
    th = summary["routing"]
    ax.axvline(max(1-th["cosine_threshold"], 1e-8), ls="--", color="gray", lw=.8)
    ax.axhline(th["distance_px"], ls="--", color="gray", lw=.8)
    ax.set(xscale="log", xlabel="1 − cosine similarity (log scale)", ylabel="Landmark displacement (native px)",
           title="Landmark pairs on held-out recordings")
    ax.legend(frameon=False, fontsize=8)
    r = pd.read_csv(out / "recall.csv").groupby(["model","lag"])[["correct","n"]].sum()
    for model, label, color, style in [
        ("current_visual", "Current vision", "#73797d", "--"), ("visual_event_slots9", "Visual event, labelled time", "#8158a5", "-"),
        ("fk_grid_slots9", "FK grid, labelled time", "#09877d", ":")]:
        s = r.loc[model]
        right.plot(s.index, 100*s.correct/s.n, style, marker="o", color=color, label=label, linewidth=2)
    gate = pd.read_csv(out / "gate_recall.csv").groupby(["gate","lag"]).correct.mean()
    for key, label, col in [("command_edge", "FK grid, command edge", "#327895"),
                            ("aperture_edge", "FK grid, aperture edge", "#bd6431")]:
        s = gate.loc[key]
        right.plot(s.index, 100*s, marker="s", color=col, label=label, linewidth=1.6)
    right.set(ylim=(-3,104), xticks=[200,500,1000], xlabel="Recall delay (original frames at 30 Hz)",
              ylabel="Correct historical destination (%)", title="Delayed recall on two held-out recordings")
    right.grid(axis="y", alpha=.2)
    right.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "routing_recall.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    draw_attention(args.cache, args.out, Path(__file__).parent)
    draw_scores(args.out)

