"""ZMQ inference server for the AG residual memory model (gr00t/model/residual_memory.py).

Same wire protocol as scripts/inference_service.py (RMBench's policy/GR00T client talks to it),
but loads GR00TResidualMemory instead of GR00T_N1_5 and runs Euler on v_ref + residual_scale * h.
residual_scale=0 gives exactly the frozen present-only v_ref, so one checkpoint serves both the
model and its own baseline.

The data config must be the per-task *history* config the model was trained with
(rmbench_observe_history / rmbench_cover_history): it sets the crop and expects a video window of
num_frames frames (oldest -> current) per request; the client picks those frames.

  python scripts/ag_residual_inference_service.py --model-path <ckpt> \
      --data-config rmbench_cover_history --port 5600 --residual-scale 1.0
"""

from dataclasses import dataclass
from typing import Optional

import torch
import tyro

from gr00t.eval.robot import RobotInferenceServer
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import COMPUTE_DTYPE, Gr00tPolicy
from gr00t.model.residual_memory import GR00TResidualMemory


class ResidualMemoryPolicy(Gr00tPolicy):
    def __init__(self, *args, residual_scale: float = 1.0, guidance_w: Optional[float] = None, **kwargs):
        self.residual_scale = residual_scale
        self.guidance_w = guidance_w
        super().__init__(*args, **kwargs)

    def _load_model(self, model_path):
        model = GR00TResidualMemory.from_pretrained(model_path, torch_dtype=COMPUTE_DTYPE)
        model.eval()
        expected = len(self._modality_config["action"].delta_indices)
        assert expected == model.action_head.config.action_horizon, (expected, model.action_head.config.action_horizon)
        n_frames = len(self._modality_config["video"].delta_indices)
        assert n_frames == model.rm_cfg["num_frames"], (n_frames, model.rm_cfg["num_frames"])
        model.to(device=self.device)
        self.model = model

    def _get_action_from_normalized_input(self, normalized_input):
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
            pred = self.model.get_action(normalized_input, residual_scale=self.residual_scale, guidance_w=self.guidance_w)
        return pred["action_pred"].float()


@dataclass
class Args:
    model_path: str
    data_config: str = "rmbench_observe_history"
    embodiment_tag: str = "new_embodiment"
    port: int = 5600
    denoising_steps: int = 4
    residual_scale: float = 1.0
    guidance_w: Optional[float] = None
    """Contrastive memory guidance: v_ref + s*[h(z_null) + w*(h(z)-h(z_null))]. None = plain residual."""


def main(args: Args):
    dc = load_data_config(args.data_config)
    policy = ResidualMemoryPolicy(
        model_path=args.model_path,
        embodiment_tag=args.embodiment_tag,
        modality_config=dc.modality_config(),
        modality_transform=dc.transform(),
        denoising_steps=args.denoising_steps,
        residual_scale=args.residual_scale,
        guidance_w=args.guidance_w,
    )
    print(f"[ag-residual-server] {args.data_config} residual_scale={args.residual_scale} guidance_w={args.guidance_w} "
          f"video window={dc.video_observation_indices} port={args.port}")
    print("Server is ready", flush=True)
    RobotInferenceServer(policy, port=args.port).run()


if __name__ == "__main__":
    main(tyro.cli(Args))
