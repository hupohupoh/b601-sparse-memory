"""Online read-before-write API. Feed command samples at sensor rate and RGB only when needed."""
import json
from pathlib import Path
import numpy as np
import torch

from train_visual import sample_tokens
from visual_bank import EventBank, VisualReader


class CommandEdge:
    def __init__(self):
        self.armed = self.seen_open = False

    def update(self, command):
        if self.seen_open and command <= .45:
            self.armed = True
        edge = self.armed and command >= .55
        if command >= .55:
            self.seen_open = True
            self.armed = False
        return edge


class StreamingMemory:
    def __init__(self, weights, arm="main"):
        self.mode = "native" if arm.startswith("native_") else ("uniform" if arm=="uniform" else "attention")
        self.model = VisualReader(arm not in ("final","native_final"),arm!="current").cuda().eval()
        self.model.load_state_dict(torch.load(Path(weights)/f"{arm}.pt",weights_only=True))
        self.threshold = json.loads((Path(weights)/f"{arm}.json").read_text())["threshold"]
        with np.load(Path(weights)/"channel_stats.npz") as stats:
            self.stats = {k:[stats[f"{k}_{i}"] for i in range(2)] for k in ("geo","deep")}
        self.reset()

    def reset(self):
        self.bank = EventBank("cuda") if self.model.memory else None
        self.previous_scene = None
        self.last_write = -10000
        self.command = CommandEdge()

    @torch.inference_mode()
    def observe(self, x, scene, t, edge, visual_tick, lags=(), progress=False):
        """The only inputs used for writing are visual descriptors, frame time and gate signals."""
        tok=self.model.fusion(*x)
        q=self.model.pool(tok)
        output={}
        for task in [*lags, *(["progress"] if progress else [])]:
            is_set=task=="progress"
            lag=0 if is_set else task
            ctx=self.model.context(q,self.bank.values[None] if self.bank else None,
                                   self.bank.times[None] if self.bank else None,
                                   torch.tensor([t],device=q.device),torch.tensor([lag],device=q.device),
                                   torch.tensor([is_set],device=q.device))
            output[task]=(self.model.progress(ctx)[0]>0).cpu().numpy() if is_set else int(self.model.recall(ctx).argmax())
        novelty=False
        if visual_tick:
            scene=scene/max(np.linalg.norm(scene),1e-8)
            novelty=(self.previous_scene is not None and
                     1-float(self.previous_scene@scene)>self.threshold and t-self.last_write>=48)
            self.previous_scene=scene
        if self.bank and (edge or novelty):
            self.bank.write(tok[0],t)
            self.last_write=t
        return output

    @torch.inference_mode()
    def step(self, reader, images, t, command, visual_tick, lags=(), progress=False):
        """images maps front/wrist to uint8 RGB HWC. For dropped intervals reset the edge detector.
        visual_tick controls novelty sampling (12 frames in the experiment). lags are in source frames.
        """
        edge=self.command.update(command)
        if not (edge or visual_tick or lags or progress):
            return {}
        d=reader.read({c:image[None] for c,image in images.items()})
        x,scene=sample_tokens(d,self.mode,self.stats)
        return self.observe([torch.from_numpy(v).cuda() for v in x],scene[0],t,edge,visual_tick,lags,progress)

