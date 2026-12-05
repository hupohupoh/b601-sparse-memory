"""Full-rate replay: infer release events from logged signals and store a grid ID on each edge."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import LAGS, tool_xyz


def fit_grid(xyz, truth):
    mu, sd = xyz.mean(0), np.maximum(xyz.std(0), 1e-5)
    z = (xyz - mu) / sd
    y = np.column_stack([truth // 3, truth % 3])
    w = np.linalg.solve(z.T @ z + .05*len(z)*np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    # Fold standardization into a six-coefficient planar calibration (metres to grid).
    weights = (w / sd[:, None]).astype("float32")
    bias = (y.mean(0) - mu @ weights).astype("float32")
    def classify(x):
        ij = np.rint(x @ weights + bias).clip(0,2).astype(int)
        return int(3*ij[0] + ij[1])
    return classify, weights, bias


def main(args):
    project = args.project.resolve()
    release = project / "datasets/b601_real_v1"
    manifest = json.loads((release / "provenance/episode_manifest.json").read_text())
    df = pd.read_parquet(release / "dataset/data/chunk-000/file-000.parquet")
    segments, coords, target = [], [], []
    for m in manifest:
        ep = m["episode_index"]
        d = df[df.episode_index == ep].sort_values("frame_index")
        states = np.stack(d["observation.state"])
        xyz = tool_xyz(states, args.urdf)[:, :2]
        meta = json.loads((project / "datasets/raw/b601_real_v1/episodes" / m["id"] / "meta.json").read_text())
        start = meta["segmentation"]["source_frame_range"][0]
        o = meta["keyframes"][-1]["frame_index"]
        label = m["task_id"]-1
        if m["split"] == "train":
            coords.append(xyz[o])
            target.append(label)
        segments.append((m["source_demo_id"], start, ep, m["split"], label, o, xyz,
                         np.stack(d.action)[:, -1], states[:, -1]))
    predict, weights, bias = fit_grid(np.stack(coords), np.array(target))
    np.savez(args.out/"grid_calibration.npz", weights=weights, bias=bias)
    matches, recall, progress = [], [], []
    for src in sorted(set(s[0] for s in segments)):
        clips = sorted(s for s in segments if s[0] == src)
        truth = [(s[1]+s[5], s[4]) for s in clips]
        for name, col, low, high in [("command_edge", 7, .45, .55), ("aperture_edge", 8, .36, .48)]:
            edges = []
            slots = np.zeros(9, dtype=[("timestamp","<i4"), ("place","u1")])
            slots["timestamp"] = -1
            cursor = 0
            last = -100
            armed, seen_open = False, False
            visited = np.uint16(0)
            for s in clips:
                _, start, ep, split, label, opened, xyz, _, _ = s
                for f, value in enumerate(s[col]):
                    t = start + f
                    if t-last > 2:  # missing/unobserved source interval; do not manufacture an edge
                        armed, seen_open = False, False
                    last = t
                    if split != "train" and f == opened:
                        bits = 0
                        for et, cell in truth:
                            if et < t:
                                bits |= 1 << cell
                        if bits:
                            progress.append(dict(src=src, gate=name, ep=ep, exact=bits == int(visited),
                                                 wrong_cells=(bits ^ int(visited)).bit_count()))
                    if split != "train" and f % 12 == 0:
                        for lag in LAGS:
                            prior = [cell for et, cell in truth if et <= t-lag]
                            if prior:
                                ok = (slots["timestamp"] >= 0) & (slots["timestamp"] <= t-lag)
                                slot = np.where(ok, slots["timestamp"], -1).argmax()
                                pred = int(slots["place"][slot]) if ok.any() else -1
                                recall.append(dict(src=src, gate=name, lag=lag, t=t, target=prior[-1],
                                                   prediction=pred, correct=pred == prior[-1]))
                    if seen_open and value <= low:
                        armed = True
                    if value >= high:
                        seen_open = True
                        if armed:
                            pred = predict(xyz[f])
                            slots[cursor] = (t, pred)
                            cursor = (cursor+1) % len(slots)
                            visited |= np.uint16(1 << pred)
                            edges.append((t, pred))
                            armed = False
            remaining = list(edges)
            for t, label in truth:
                nearby = [(abs(et-t), et, cell) for et, cell in remaining if -2 <= et-t <= 25]
                if nearby:
                    _, et, pred = min(nearby)
                    remaining.remove((et, pred))
                    matches.append((src, clips[0][3], name, t, et-t, label, pred, "matched"))
                else:
                    matches.append((src, clips[0][3], name, t, np.nan, label, -1, "missed"))
            matches.extend((src, clips[0][3], name, t, np.nan, -1, p, "extra") for t, p in remaining)
    pd.DataFrame(matches, columns="src split gate time offset label prediction status".split()).to_csv(args.out/"gate_events.csv", index=False)
    pd.DataFrame(recall).to_csv(args.out/"gate_recall.csv", index=False)
    pd.DataFrame(progress).to_csv(args.out/"gate_progress.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--urdf", type=Path, required=True)
    main(p.parse_args())

