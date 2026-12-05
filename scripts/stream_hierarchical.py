"""Stage-two RGB-to-memory stream. The frozen front end, gate and FIFO capacity are unchanged."""
from pathlib import Path
import numpy as np
import torch
from hierarchical_memory import HierarchicalReader,TypedBank
from stream_visual import StreamingMemory,CommandEdge


class HierarchicalStream(StreamingMemory):
    def __init__(self,weights,stage2_weights,arm="native_main",release_only=False):
        super().__init__(weights,arm)
        self.reader=HierarchicalReader().cuda().eval()
        self.reader.load_state_dict(torch.load(Path(stage2_weights)/f"{arm}.pt",weights_only=True))
        self.release_only=release_only

    def reset(self):
        self.bank=TypedBank("cuda")
        self.previous_scene=None
        self.last_write=-10000
        self.command=CommandEdge()

    @torch.inference_mode()
    def observe(self,x,scene,t,edge,visual_tick,lags=(),progress=False):
        token=self.model.fusion(*x)
        current=self.model.pool(token)
        result={}
        for key in [*lags,*(["progress"] if progress else [])]:
            now=torch.tensor([t],device=token.device)
            lag=torch.tensor([0 if key=="progress" else key],device=token.device)
            recall,occupancy=self.reader.read_bank(self.model,self.bank,current,now,lag,self.release_only)
            result[key]=(occupancy[0]>.5).cpu().numpy() if key=="progress" else int(recall.argmax())
        novelty=False
        if visual_tick:
            scene=scene/max(np.linalg.norm(scene),1e-8)
            novelty=(self.previous_scene is not None and 1-float(self.previous_scene@scene)>self.threshold
                     and t-self.last_write>=48)
            self.previous_scene=scene
        if edge or novelty:
            self.bank.write(token[0],t,trigger_type=edge)
            self.last_write=t
        return result

