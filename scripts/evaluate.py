"""Evaluate frame probes, landmark routing and causal delayed recall on held-out source demos."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

METHODS = ("all", "uniform20", "attention20", "content20")
LAGS = (200, 500, 1000)


def ridge(x, y, train):
    a, b = x[train], y[train]
    mu, scale = a.mean(0), np.maximum(a.std(0), 1e-5)
    a = (a - mu) / scale
    weights = np.linalg.solve(a.T @ a + .05 * len(a) * np.eye(a.shape[1]), a.T @ (b - b.mean(0)))
    return ((x - mu) / scale) @ weights + b.mean(0)


def project(x, train, dim=128):
    """Principal components fit on training observations only, no per-frame test normalization."""
    x = x.astype(np.float32)
    centered = x - x[train].mean(0)
    a = centered[train]
    eig, u = np.linalg.eigh(a @ a.T)
    take = np.flatnonzero(eig > eig[-1] * 1e-7)[::-1][:dim]
    basis = a.T @ (u[:, take] / np.sqrt(eig[take]))
    return centered @ basis


def encode_int8(z):
    scale = (np.maximum(abs(z).max(1), 1e-6) / 127).astype(np.float16)
    codes = np.rint(z / scale[:, None]).clip(-127, 127).astype(np.int8)
    return codes, scale


def decoded(codes, scale):
    return codes.astype(np.float32) * scale[:, None]


def tool_xyz(states, urdf):
    """B601-DM forward kinematics to end_link in the supplied real-arm URDF."""
    robot = ElementTree.parse(urdf)
    transforms = np.tile(np.eye(4), (len(states), 1, 1))
    for col, name in enumerate([f"joint{i}" for i in range(1, 7)] + ["end_joint"]):
        joint = robot.find(f".//joint[@name='{name}']")
        origin = joint.find("origin")
        r, p, y = np.fromstring(origin.get("rpy"), sep=" ")
        sx, sy, sz = np.sin([r, p, y])
        cx, cy, cz = np.cos([r, p, y])
        fixed = np.eye(4)
        fixed[:3, :3] = [[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                         [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx], [-sy, cy*sx, cy*cx]]
        fixed[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        transforms = transforms @ fixed
        if name != "end_joint":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            assert np.array_equal(abs(axis), [0, 0, 1])
            theta = states[:, col] * axis[2]
            motion = np.tile(np.eye(4), (len(states), 1, 1))
            motion[:, 0, 0] = motion[:, 1, 1] = np.cos(theta)
            motion[:, 1, 0], motion[:, 0, 1] = np.sin(theta), -np.sin(theta)
            transforms = transforms @ motion
    return transforms[:, :3, 3]


def patch(xy):
    # 320x180 thumbnail -> 512x288 image with 224 top-padding pixels.
    x, y = xy
    return int((224 + 1.6 * y) // 64) * 8 + int(x // 40)


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))


def read_data(cache, annotations, box_file):
    landmarks = pd.read_csv(annotations).set_index("episode")
    boxes = pd.read_csv(box_file).set_index("episode")
    cell = np.arange(64)
    left = 40 * (cell % 8)
    top_y = 40 * (cell // 8) - 140
    rows, pairs, details = [], [], []
    arrays = {"task": [], "neutral": []}
    for path in sorted(cache.glob("episode_*.npz")):
        ep = int(path.stem.split("_")[1])
        with np.load(path) as d:
            frames, diag = d["frames"], d["diag"]
            train, src = str(d["split"]) == "train", str(d["src"])
            label, start = int(d["label"]), int(d["start"])
            for key in arrays:
                arrays[key].append(d[key])
            positions = {}
            if ep in landmarks.index:
                coords = landmarks.loc[ep].to_numpy().reshape(4, 2)
                positions = dict(zip(diag, coords, strict=True))
                tok = d["diag_tokens"].astype(np.float32)  # [keyframe, layer, patch, dim]
                base = tok[0, :, patch(coords[0])].ravel()
                # Distinct landmark control is the board's fixed lower-right corner.
                for group, k, xy in [("adjacent", 1, coords[1]), ("displaced", 3, coords[3]),
                                      ("different", 0, np.array([195, 102]))]:
                    other = tok[k, :, patch(xy)].ravel()
                    pairs.append(dict(episode=ep, train=train, kind=group, cosine=cos(base, other),
                                      distance_px=float(np.linalg.norm(coords[0] - xy) * 4),
                                      same_patch=patch(coords[0]) == patch(xy)))
            for j, f in enumerate(frames):
                xy = positions.get(f, (np.nan, np.nan))
                use = f in (diag[0], diag[2], diag[3]) and f in positions
                probs = d["attention"][j, :, 0].astype(np.float32)
                touched = None
                if use and ep in boxes.index:
                    col = {diag[0]: "close_box", diag[2]: "carry_box", diag[3]: "open_box"}[f]
                    x1, y1, x2, y2 = np.fromstring(boxes.loc[ep, col], sep=" ")
                    touched = (left < x2) & (left + 40 > x1) & (top_y < y2) & (top_y + 40 > y1)
                for name, score in zip(("L4", "L8", "L12", "L16", "mean8_12_16"),
                                       [*probs, probs[1:].mean(0)], strict=True):
                    if not use:
                        continue
                    for variant in ["raw", "content"]:
                        scores = score.copy()
                        if variant == "content":
                            scores[:24] = -np.inf
                        top = np.argsort(-scores, kind="stable")[:13]
                        # Second landmark only at the open event: approximate annotated goal-cell centre.
                        goal = patch(([161, 174, 187][label % 3], [70, 83, 96][label // 3]))
                        details.append(dict(episode=ep, frame=int(f), train=train, layer=name, variant=variant,
                                            hit=int(patch(xy) in top), padding=int((top < 24).sum()),
                                            box_hits=int(touched[top].sum()) if touched is not None else np.nan,
                                            box_patches=int(touched.sum()) if touched is not None else np.nan,
                                            goal_hit=int(goal in top) if f == diag[3] else np.nan))
                rows.append(dict(ep=ep, frame=int(f), t=start+int(f), src=src, train=train, label=label,
                                 release=f == diag[3], periodic=f % 12 == 0,
                                 phase=int(f >= diag[0]) + int(f >= diag[3]),
                                 x=xy[0]*4 if use else np.nan, y=xy[1]*4 if use else np.nan,
                                 state=d["state"][j]))
    assert len(arrays["task"]) == 98
    return pd.DataFrame(rows), {k: np.concatenate(v) for k, v in arrays.items()}, pd.DataFrame(pairs), pd.DataFrame(details)


def balanced(true, pred):
    return float(np.mean([np.mean(pred[true == c] == c) for c in np.unique(true)]))


def routing(pairs):
    def classify(x, sim, dist):
        return np.where(x.cosine < sim, "different", np.where(x.distance_px < dist, "adjacent", "displaced"))
    tr = pairs[pairs.train]
    # Keep 'displaced' as a temporal pair label; small genuine displacements are hard cases.
    values = np.sort(tr.cosine.unique())
    cutoffs = np.r_[values[0] - 1e-7, (values[:-1] + values[1:]) / 2, values[-1] + 1e-7]
    candidates = [(np.mean(classify(tr, s, d) == tr.kind), s, d)
                  for s in cutoffs for d in (8, 16, 32, 48, 64, 96, 128)]
    _, s, d = max(candidates, key=lambda v: v[0])
    pairs["prediction"] = classify(pairs, s, d)
    return {"cosine_threshold": float(s), "distance_px": d,
            "validation_accuracy": float((pairs[~pairs.train].kind == pairs[~pairs.train].prediction).mean())}


def delayed_queries(rows, lag):
    idx, target = [], []
    for _, g in rows.groupby("src"):
        events = g[g.release].sort_values("t")
        for i, q in g[g.periodic].iterrows():
            prior = events[events.t <= q.t-lag]
            if len(prior):
                idx.append(i)
                target.append(prior.index[-1])
    return np.array(idx), np.array(target)


def stream(rows, predictions, lag, cap, schedule):
    """Read before write. Slots store timestamp and an event payload (ID or vector)."""
    pred = np.full(len(rows), -1, np.int16)
    vectors = isinstance(predictions, tuple)
    if vectors:
        codes, scales, decode = predictions
    for _, group in rows.groupby("src"):
        fields = [("t", "<i4"), ("code", "i1", codes.shape[1]), ("scale", "<f2")] if vectors else [
            ("t", "<i4"), ("place", "u1")]
        slots = np.zeros(cap, dtype=fields)
        slots["t"] = -1
        cursor = 0
        last_write = -10**9
        for i, row in group.sort_values("t").iterrows():
            valid = (slots["t"] >= 0) & (slots["t"] <= row.t-lag)
            if valid.any():
                j = np.where(valid, slots["t"], -1).argmax()
                if vectors:
                    pred[i] = decode(slots["code"][j] * np.float32(slots["scale"][j]))
                else:
                    pred[i] = slots["place"][j]
            write = row.release if schedule == "release" else (row.periodic and row.t - last_write >= schedule)
            if write:
                slots[cursor] = (row.t, codes[i], scales[i]) if vectors else (row.t, predictions[i])
                cursor = (cursor + 1) % cap
                last_write = row.t
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--landmarks", type=Path, default=Path(__file__).with_name("front_landmarks.csv"))
    parser.add_argument("--boxes", type=Path, default=Path(__file__).with_name("front_boxes.csv"))
    parser.add_argument("--urdf", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows, features, pairs, details = read_data(args.cache, args.landmarks, args.boxes)
    train = rows.train.to_numpy()
    val = ~train
    release = rows.release.to_numpy()
    geo = rows.x.notna().to_numpy()
    phase = rows.phase.to_numpy()
    label = rows.label.to_numpy()
    phase_y = np.eye(3)[phase]
    place_y = np.eye(9)[label]
    probes, recognition, recall = [], [], []
    details.to_csv(out / "attention.csv", index=False)
    thresholds = routing(pairs)
    pairs.to_csv(out / "routing.csv", index=False)
    models = {}
    for m, method in enumerate(METHODS):
        for layers, layer_slice in [("early", slice(0, 1)), ("final", slice(1, 2)), ("fused", slice(None))]:
            z = project(features["task"][:, m, layer_slice].reshape(len(rows), -1), train, 64)
            # PCA and all supervised heads use the training source groups.
            ph = ridge(z, phase_y, train).argmax(1)
            xy = ridge(z, rows[["x", "y"]].to_numpy(), train & geo)
            error = np.linalg.norm(xy[val & geo] - rows.loc[val & geo, ["x", "y"]], axis=1)
            probes.append(dict(method=method, layers=layers, phase_bal_acc=balanced(phase[val], ph[val]),
                               xy_error_px=float(error.mean())))
        for layers, layer_slice in [("final", slice(1, 2)), ("fused", slice(None))]:
            full = project(features["neutral"][:, m, layer_slice].reshape(len(rows), -1), train)
            for dim in (16, 32, 64, 128):
                z = full[:, :dim]
                codes, scale = encode_int8(z)
                for precision, vector in [("int8", decoded(codes, scale)), ("float32", z)]:
                    pred = ridge(vector, place_y, train & release).argmax(1)
                    name = f"{method}_{layers}_{dim}_{precision}"
                    for source, ids in rows[val & release].groupby("src").groups.items():
                        recognition.append(dict(model=name, src=source, correct=int((pred[ids] == label[ids]).sum()),
                                                count=len(ids)))
                    if name == "content20_fused_64_int8":
                        models["visual_event"] = pred
                        visual = vector
                        # Affine readout folded into weights for decoding directly from the bank.
                        a = vector[train & release]
                        b = place_y[train & release]
                        mu, sd = a.mean(0), np.maximum(a.std(0), 1e-5)
                        a = (a - mu) / sd
                        w = np.linalg.solve(a.T @ a + .05 * len(a) * np.eye(a.shape[1]), a.T @ (b - b.mean(0)))
                        def decode(v):
                            return np.argmax(((v - mu) / sd) @ w + b.mean(0))
                        models["visual_vector"] = (codes, scale, decode)
    state = np.stack(rows.state)
    xyz = tool_xyz(state, args.urdf)
    models["joint_event"] = ridge(state, place_y, train & release).argmax(1)
    grid = np.column_stack([label // 3, label % 3])
    for key, descriptor in [("joint_grid", state[:, :6]), ("fk_grid", xyz[:, :2]), ("visual_grid", visual),
                            ("joint_visual_grid", np.column_stack([state[:, :6], visual]))]:
        xy = np.rint(ridge(descriptor, grid, train & release)).clip(0, 2).astype(int)
        models[key] = xy[:, 0] * 3 + xy[:, 1]
    # Upper bound using the historical command's named destination.
    models["command_oracle"] = label
    for src, ids in rows[val & release].groupby("src").groups.items():
        for key in ("joint_event", "joint_grid", "fk_grid", "visual_grid", "joint_visual_grid"):
            recognition.append(dict(model=key, src=src, correct=int((models[key][ids] == label[ids]).sum()),
                                    count=len(ids)))
    decisions = rows.loc[val & release, ["ep", "src", "t", "label"]].copy()
    for key, pred in models.items():
        if key != "visual_vector":
            decisions[key] = pred[decisions.index]
    decisions.to_csv(out / "decisions.csv", index=False)
    # Can a 9-bit visited-cell mask support the next multistep decision?
    # Query just before each release. Neither the current event nor future cells enter the mask.
    progress = []
    for src, group in decisions.groupby("src"):
        for key in [k for k in models if k != "visual_vector"]:
            mask, truth = 0, 0
            for _, e in group.sort_values("t").iterrows():
                if truth:
                    progress.append(dict(src=src, model=key, episode=e.ep, exact=mask == truth,
                                         wrong_cells=(mask ^ truth).bit_count(), expected_mask=truth, mask=mask))
                mask |= 1 << int(e[key])
                truth |= 1 << int(e.label)
    erows = rows[release]
    prior_sets = np.zeros((len(rows), 9))
    for _, group in erows.groupby("src"):
        visited = np.zeros(9)
        for i in group.sort_values("t").index:
            prior_sets[i] = visited
            visited[label[i]] = 1
    now_set = ridge(visual, prior_sets, train & release) >= .5
    for i in erows[val[release]].index:
        if prior_sets[i].any():
            truth_bits = prior_sets[i].astype(bool)
            progress.append(dict(src=rows.src[i], model="current_visual", episode=rows.ep[i],
                                 exact=np.array_equal(now_set[i], truth_bits),
                                 wrong_cells=int((now_set[i] != truth_bits).sum()),
                                 expected_mask=int(truth_bits @ (2 ** np.arange(9))),
                                 mask=int(now_set[i] @ (2 ** np.arange(9)))))
    pd.DataFrame(progress).to_csv(out / "progress.csv", index=False)
    for lag in LAGS:
        q, target = delayed_queries(rows, lag)
        qtrain = train[q]
        truth = label[target]
        prior = np.bincount(truth[qtrain], minlength=9).argmax()
        current = ridge(visual[q], np.eye(9)[truth], qtrain).argmax(1)
        def record(name, p):
            for source in sorted(rows.src[val].unique()):
                take = rows.src.to_numpy()[q] == source
                recall.append(dict(lag=lag, model=name, src=source, n=int(take.sum()),
                                   distinct_events=len(np.unique(target[take])),
                                   missed=int((p[take] < 0).sum()), correct=int((p[take] == truth[take]).sum())))
        record("train_prior", np.full(len(q), prior))
        record("current_visual", current)
        record("current_joint", ridge(state[q], np.eye(9)[truth], qtrain).argmax(1))
        for name, pred in models.items():
            for cap in (1, 4, 8, 9, 16):
                result = stream(rows, pred, lag, cap, "release")
                if name == "visual_vector":
                    np.testing.assert_array_equal(result, stream(rows, models["visual_event"], lag, cap, "release"))
                record(f"{name}_slots{cap}", result[q])
        for stride in (12, 144):
            record(f"visual_period{stride}_slots8", stream(rows, models["visual_event"], lag, 8, stride)[q])
    pd.DataFrame(probes).to_csv(out / "probes.csv", index=False)
    pd.DataFrame(recognition).to_csv(out / "recognition.csv", index=False)
    pd.DataFrame(recall).to_csv(out / "recall.csv", index=False)
    phase_bins = np.minimum(rows.frame.to_numpy() // 12, 16)
    clock = np.array([np.bincount(phase[train & (phase_bins == b)], minlength=3).argmax() for b in phase_bins])
    xy0 = rows.loc[train & geo, ["x", "y"]].mean().to_numpy()
    summary = dict(clock_phase_bal_acc=balanced(phase[val], clock[val]),
                   constant_xy_error_px=float(np.linalg.norm(rows.loc[val & geo, ["x", "y"]] - xy0, axis=1).mean()),
                   train_frames=int(train.sum()), validation_frames=int(val.sum()),
                   train_episodes=int(rows[train].ep.nunique()), val_episodes=int(rows[val].ep.nunique()),
                   train_geometry=int((train & geo).sum()), val_geometry=int((val & geo).sum()),
                   routing=thresholds, phase_train=np.bincount(phase[train]).tolist(),
                   phase_val=np.bincount(phase[val]).tolist(), gpu="NVIDIA A800", widths=[64, 960],
                   sources_val=sorted(rows[val].src.unique()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

