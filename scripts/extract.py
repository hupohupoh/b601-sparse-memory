"""Offline frozen-prefix diagnostics for the B601 real-v1 SmolVLA checkpoint."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

CAMS = ("front", "wrist")
LAYERS = (3, 7, 11, 15)  # zero-based; selection averages the last three sampled layers
CAL_EP = (1, 12, 24, 32, 40, 67, 76, 84, 93)
NEUTRAL = "Pick up the white block and place it on the board."
METHODS = ("all", "uniform20", "attention20", "content20")


class PrefixReader:
    def __init__(self, checkpoint, root):
        cfg = SmolVLAConfig.from_pretrained(str(checkpoint), local_files_only=True)
        cfg.vlm_model_name = str(root / "models/SmolVLM2-500M-Video-Instruct")
        cfg.load_vlm_weights = cfg.compile_model = False
        cfg.device = "cuda"
        self.policy = SmolVLAPolicy.from_pretrained(str(checkpoint), config=cfg, strict=True,
                                                    local_files_only=True).cuda().eval()
        self.pre, _ = make_pre_post_processors(cfg, pretrained_path=str(checkpoint),
                                               preprocessor_overrides={"device_processor": {"device": "cuda"}})
        self.core = self.policy.model
        self.vlm = self.core.vlm_with_expert
        assert list(cfg.image_features) == [f"observation.images.{cam}" for cam in CAMS]
        assert not cfg.add_image_special_tokens and self.vlm.num_vlm_layers == 16
        layers = self.vlm.get_vlm_model().text_model.layers
        layers[3].input_layernorm.register_forward_pre_hook(self.save_early)
        self.attend = self.vlm.eager_attention_forward
        self.vlm.eager_attention_forward = self.capture_attention

    def save_early(self, module, args):
        self.early = args[0][:, :128]

    def capture_attention(self, mask, batch, head_dim, q, k, v):
        layer = self.layer
        self.layer += 1
        if layer in LAYERS:
            # Reconstruct native scaled post-RoPE QK, including the prefix mask and GQA.
            nq = self.valid_text.shape[1]
            query = q[:, 128:128 + nq].transpose(1, 2).float()
            key = k.repeat_interleave(q.size(2) // k.size(2), dim=2).transpose(1, 2).float()
            score = (query @ key.transpose(-1, -2)) * head_dim ** -0.5
            score.masked_fill_(~mask[:, None, 128:128 + nq], torch.finfo(score.dtype).min)
            probs = score.softmax(-1)[..., :128].mean(dim=1)
            weights = self.valid_text.float()
            self.maps.append((probs * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True))
        return self.attend(mask, batch, head_dim, q, k, v)

    def __call__(self, frames, states, texts):
        batch = {"task": texts, "observation.state": torch.from_numpy(states)}
        for cam, rgb in frames.items():
            batch[f"observation.images.{cam}"] = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
        batch = self.pre(batch)
        imgs, valid = self.policy.prepare_images(batch)
        self.valid_text = batch[OBS_LANGUAGE_ATTENTION_MASK]
        prefix, pad, mask = self.core.embed_prefix(imgs, valid, batch[OBS_LANGUAGE_TOKENS],
                                                   self.valid_text, self.policy.prepare_state(batch))
        assert prefix.shape[1] == 128 + self.valid_text.shape[1] + 1
        self.maps, self.layer = [], 0
        outputs, _ = self.vlm.forward(attention_mask=make_att_2d_masks(pad, mask),
                                      position_ids=pad.long().cumsum(1) - 1,
                                      inputs_embeds=[prefix, None], use_cache=True)
        # Post-shuffle 8x8 cells per camera. Each token covers 64x64 model pixels.
        maps = torch.stack(self.maps, 1).reshape(len(texts), 4, 2, 64)
        score = maps[:, 1:].mean(1)
        feat = torch.stack([F.layer_norm(x.float(), (x.shape[-1],)) for x in
                            (self.early, outputs[0][:, :128])], dim=1)
        feat = feat.reshape(len(texts), 2, 2, 64, -1)
        # Keep 13/64 per view for equal cost. Content excludes rows wholly in top padding.
        ids = torch.arange(64, device="cuda")
        content = score.masked_fill(ids < 24, -torch.inf)
        uniform = ((torch.arange(13, device="cuda") + .5) * 64 / 13).long()
        selected = [ids.expand_as(score), uniform.expand(*score.shape[:2], -1),
                    score.topk(13).indices, content.topk(13).indices]
        pooled = []
        for index in selected:
            picked = feat.gather(3, index[:, None, :, :, None].expand(-1, 2, -1, -1, feat.size(-1)))
            pooled.append(picked.mean(3))
        return [x.detach().float().cpu().numpy() for x in
                (torch.stack(pooled, 1), maps, feat)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--episodes", type=int, nargs="+", help="Re-extract specific episode indices")
    args = p.parse_args()
    root, out = args.project.resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    release = root / "datasets/b601_real_v1"
    ck = root / "outputs/train/smolvla_b601_real_train_20261127T005229Z_333108/checkpoints/005000/pretrained_model"
    reader = PrefixReader(ck, root)
    df = pd.read_parquet(release / "dataset/data/chunk-000/file-000.parquet")
    episodes = pd.read_parquet(release / "dataset/meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    manifest = json.loads((release / "provenance/episode_manifest.json").read_text())
    split = json.loads((release / "configs/splits.json").read_text())
    train = set(split["train_source_groups"])
    val = set(split["val_source_groups"])
    assert train.isdisjoint(val)
    videos = {cam: cv2.VideoCapture(str(release / f"dataset/videos/observation.images.{cam}/chunk-000/file-000.mp4")) for cam in CAMS}
    for entry in manifest:
        ep = entry["episode_index"]
        if args.episodes is not None and ep not in args.episodes:
            continue
        raw = root / "datasets/raw/b601_real_v1/episodes" / entry["id"]
        meta = json.loads((raw / "meta.json").read_text())
        seg = meta["segmentation"]
        assert (entry["source_demo_id"] in train) == (entry["split"] == "train")
        assert [k["action"] for k in meta["keyframes"]] == ["close", "open"]
        close, opened = [k["frame_index"] for k in meta["keyframes"]]
        row = episodes.loc[ep]
        sub = df[df.episode_index == ep].sort_values("frame_index")
        state = np.stack(sub["observation.state"]).astype("float32")
        n = len(state)
        assert list(sub.frame_index) == list(range(n)) and meta["success"]
        diag = [close, close + 2, (close + opened) // 2, opened]
        keep = sorted(set(range(0, n, 12)) | set(diag) | {n - 1})
        assert 0 <= min(keep) and max(keep) < n
        detailed = ep in CAL_EP or entry["source_demo_id"] in val
        frames = {}
        for cam, cap in videos.items():
            start = round(row[f"videos/observation.images.{cam}/from_timestamp"] * cap.get(cv2.CAP_PROP_FPS))
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            data = []
            for f in range(n):
                if not cap.grab():
                    raise ValueError((ep, cam, f))
                if f in keep:
                    ok, bgr = cap.retrieve()
                    assert ok
                    data.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    if detailed and cam == "front" and f in diag:
                        cv2.imwrite(str(out / f"front_{ep}_{f}.jpg"), cv2.resize(bgr, (640, 360)))
            frames[cam] = np.stack(data)
        record = dict(frames=keep, diag=diag, state=state[keep], close=close, opened=opened,
                      src=entry["source_demo_id"], start=seg["source_frame_range"][0],
                      step=seg["subtask_index"], label=entry["task_id"] - 1, split=entry["split"])
        # The neutral run supplies no destination text to the historical place decoder.
        with torch.inference_mode():
            for mode, prompt in [("task", entry["task"]), ("neutral", NEUTRAL)]:
                pooled, maps, tokens = [], [], {}
                for i in range(0, len(keep), args.batch):
                    sl = slice(i, i + args.batch)
                    emb, att, patches = reader({k: v[sl] for k, v in frames.items()},
                                               state[keep][sl], [prompt] * len(keep[sl]))
                    pooled.append(emb)
                    maps.append(att)
                    if detailed and mode == "task":
                        tokens.update({f: patches[j, :, 0] for j, f in enumerate(keep[sl]) if f in diag})
                record[mode] = np.concatenate(pooled)
                if mode == "task":
                    record["attention"] = np.concatenate(maps)
                    if detailed:
                        record["diag_tokens"] = np.stack([tokens[f] for f in diag])
        np.savez(out / f"episode_{ep:03d}.npz", **record)
        if ep % 10 == 0:
            print("episodes processed", ep + 1, flush=True)
    for cap in videos.values():
        cap.release()


if __name__ == "__main__":
    main()

