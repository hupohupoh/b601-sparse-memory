"""Cache aligned native SigLIP and language-model visual features. No destination in the prompt."""
import argparse
import json
from pathlib import Path

from extract import CAMS, NEUTRAL, PrefixReader, cv2, np, pd, torch


class NativeReader(PrefixReader):
    def __init__(self, checkpoint, root):
        super().__init__(checkpoint, root)
        self.policy.requires_grad_(False)
        blocks = self.vlm.get_vlm_model().vision_model.encoder.layers
        self.mid = []
        self.affinity = []
        self.capture = False
        self.mid_index = len(blocks) // 2
        blocks[self.mid_index].register_forward_hook(self.geometry)
        blocks[-1].layer_norm1.register_forward_hook(self.vision_attention)
        self.last = blocks[-1].self_attn

    def geometry(self, module, args, out):
        if self.capture:
            assert out.shape[1] == 1024
            self.mid.append(out)

    def vision_attention(self, module, args, h):
        if self.capture:
            a = self.last
            q, k = [fn(h).reshape(len(h), 1024, -1, a.head_dim).transpose(1, 2)
                    for fn in (a.q_proj, a.k_proj)]
            self.affinity.append(((q @ k.transpose(-2, -1)) * a.scale).softmax(-1).mean(1))

    def read(self, images, padded=False):
        self.capture = not padded
        self.mid.clear()
        self.affinity.clear()
        # Central square preserves aspect ratio; no camera- or target-dependent calibration.
        rgb = {k: v if padded else v[:, :, 280:1000] for k, v in images.items()}
        b = len(rgb["front"])
        _, maps, feat = self(rgb, np.zeros((b, 7), np.float32), [NEUTRAL]*b)
        coarse = maps[:, 1:].mean(1)
        if padded:
            return coarse
        assert len(self.mid) == len(self.affinity) == 2
        mass = torch.tensor(coarse, device="cuda").reshape(b, 2, 8, 8)
        lifted = mass.repeat_interleave(4, 2).repeat_interleave(4, 3).flatten(2) / 16
        attention = torch.stack(self.affinity, 1)
        native = .5 * (lifted + (lifted.unsqueeze(-2) @ attention).squeeze(-2))
        # In each 2x2 native window pool four mid-ViT features, preserving four slots per 8x8 parent.
        geom = torch.stack(self.mid, 1).reshape(b, 2, 16, 2, 16, 2, -1)
        weight = native.reshape(b, 2, 16, 2, 16, 2, 1)
        geo = (geom * weight).sum((3, 5)) / weight.sum((3, 5)).clamp_min(1e-10)
        # Independent native ranking: group the 208 winning fine patches in Morton order.
        # Each group of four yields one slot, the same 52 slots per camera as the parent selection.
        ids = native.topk(208, dim=-1).indices
        xx, yy = ids % 32, ids // 32
        morton = torch.zeros_like(ids)
        for bit in range(5):
            morton |= ((xx >> bit) & 1) << (2 * bit)
            morton |= ((yy >> bit) & 1) << (2 * bit + 1)
        ids = ids.gather(-1, morton.argsort(-1))
        raw_mid = torch.stack(self.mid, 1)
        picked = raw_mid.gather(2, ids[..., None].expand(-1, -1, -1, raw_mid.shape[-1]))
        rank_geo = picked.reshape(b, 2, 52, 4, -1).mean(3)
        return dict(rank_geo=rank_geo.half().cpu().numpy(), rank_ids=ids.short().cpu().numpy(),
                    geo=geo.flatten(2, 3).half().cpu().numpy(), deep=feat[:, 1],
                    score=coarse, native=native.cpu().numpy())


def main(args):
    root = Path.cwd()
    ds = root / "datasets/b601_real_v1"
    ck = root / "outputs/train/smolvla_b601_real_train_20261127T005229Z_333108/checkpoints/005000/pretrained_model"
    reader = NativeReader(ck, root)
    print("mid block (zero-based)", reader.mid_index, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    meta = pd.read_parquet(ds / "dataset/meta/episodes/chunk-000/file-000.parquet").set_index("episode_index")
    data = pd.read_parquet(ds / "dataset/data/chunk-000/file-000.parquet")
    manifest = json.loads((ds / "provenance/episode_manifest.json").read_text())
    videos = {cam: cv2.VideoCapture(str(ds / f"dataset/videos/observation.images.{cam}/chunk-000/file-000.mp4")) for cam in CAMS}
    last_src, last_t, armed, seen_open = None, -100, False, False
    for m in manifest:
        ep, src = m["episode_index"], m["source_demo_id"]
        info = json.loads((root / "datasets/raw/b601_real_v1/episodes" / m["id"] / "meta.json").read_text())
        start = info["segmentation"]["source_frame_range"][0]
        close, opened = [k["frame_index"] for k in info["keyframes"]]
        command = np.stack(data[data.episode_index == ep].sort_values("frame_index").action)[:, -1]
        edges = []
        for f, value in enumerate(command):
            if src != last_src or start+f-last_t > 2:
                armed, seen_open = False, False
            if seen_open and value <= .45:
                armed = True
            if value >= .55:
                seen_open = True
                if armed:
                    edges.append(f)
                    armed = False
            last_src, last_t = src, start+f
        diag = [close, (close+opened)//2, opened]
        delayed = {min(edge + offset, len(command)-1) for edge in edges for offset in args.release_offsets}
        keep = sorted(set(range(0,len(command),12)) | set(diag) | set(edges) | delayed)
        images = {}
        for cam, cap in videos.items():
            assert cap.set(1, round(meta.loc[ep, f"videos/observation.images.{cam}/from_timestamp"]*30))
            frames = []
            for f in range(keep[-1]+1):
                assert cap.grab()
                if f in keep:
                    ok, img = cap.retrieve()
                    assert ok and img.shape[:2] == (720,1280)
                    frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            images[cam] = np.stack(frames)
        accum = {}
        for j in range(0,len(keep),4):
            vals = reader.read({c:v[j:j+4] for c,v in images.items()})
            for k,v in vals.items():
                accum.setdefault(k, []).append(v)
        arrays = {k:np.concatenate(v) for k,v in accum.items()}
        if m["split"] != "train":
            ix = [keep.index(f) for f in diag]
            arrays["before"] = reader.read({c:v[ix] for c,v in images.items()}, padded=True)
            if ep == 44:
                for i,j in enumerate(ix):
                    cv2.imwrite(str(args.out/f"example_{i}.jpg"), cv2.cvtColor(images["front"][j], cv2.COLOR_RGB2BGR))
        np.savez(args.out/f"ep{ep:03}.npz", **arrays, length=len(command), frames=keep, edges=np.isin(keep,edges),
                 src=src, start=start, label=m["task_id"]-1, split=m["split"], diag=diag)
        if ep%10 == 0:
            print(ep, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--release-offsets", nargs="*", type=int, default=[])
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    with torch.inference_mode():
        main(p.parse_args())

