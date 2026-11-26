"""Stage 2 of the AG residual memory model: freeze a present-only GR00T (v_ref) and train only
the memory encoder + residual head h on  || sg[v_ref] + h(sg[hidden_ref], tau, z) - (a - eps) ||^2.
See gr00t/model/residual_memory.py.

Logged next to `loss` (all averaged over the logging window):
  ref_loss        loss of v_ref alone (= `loss` at step 0, since h starts at exactly 0)
  loss_gain       ref_loss - loss: how much the past explains beyond the present
  h_rms           size of the residual h predicts
  res_target_rms  size of the residual v_ref leaves (target - v_ref)
  h_cos_residual  cosine(h, target - v_ref) per sample
  z_std           spread of z across the batch (collapse check)
With --cotrain (AG recipe: v_bc co-trained from the base model, no stage 1) also:
  bc_loss         v_bc's own flow-matching loss (current frame only)
  cond_loss       loss of sg[v_bc] + h;  loss = cond_loss + uncond_loss_weight * bc_loss
"""

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Literal, Optional

import numpy as np
import torch
import tyro
from transformers import TrainingArguments

from gr00t.experiment.dataset_builder import build_train_dataset
from gr00t.experiment.runner import TrainRunner
from gr00t.experiment.trainer import DualBrainTrainer
from gr00t.model.residual_memory import DEFAULT_RESIDUAL_MEMORY_CFG, GR00TResidualMemory


@dataclass
class ArgsConfig:
    dataset_path: List[str]
    """Dataset directories (one per data config if several configs are given)."""
    vref_path: Optional[str] = None
    """Present-only GR00T checkpoint (stage 1 output) used as the frozen v_ref (frozen mode)."""
    cotrain: bool = False
    """Co-train v_bc from --base-model-path jointly with h (AG recipe); no stage-1 checkpoint."""
    base_model_path: str = "nvidia/GR00T-N1.5-3B"
    """Initialisation of v_bc in co-train mode."""
    uncond_loss_weight: float = DEFAULT_RESIDUAL_MEMORY_CFG["uncond_loss_weight"]
    """Weight of v_bc's BC loss in co-train mode (AG default 0.1)."""
    data_config: str = "rmbench_observe_history,rmbench_cover_history"
    """History-window data config(s) with per_frame_vlm=True; comma separated = one per dataset."""
    output_dir: str = "/tmp/gr00t_ag_residual"
    batch_size: int = 32
    max_steps: int = 40000
    save_steps: int = 5000
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    warmup_ratio: float = 0.05
    dataloader_num_workers: int = 8
    gradient_accumulation_steps: int = 1
    report_to: Literal["wandb", "tensorboard"] = "wandb"
    embodiment_tag: str = "new_embodiment"
    video_backend: Literal["torchcodec", "decord", "torchvision_av"] = "torchvision_av"
    balance_dataset_weights: bool = False
    balance_trajectory_weights: bool = True
    mem_type: Literal["framepool", "query"] = DEFAULT_RESIDUAL_MEMORY_CFG["mem_type"]
    """framepool: one zero-init attention-pooled token per past frame; query: 16-query cross-attn."""
    mem_dim: int = DEFAULT_RESIDUAL_MEMORY_CFG["mem_dim"]
    mem_num_queries: int = DEFAULT_RESIDUAL_MEMORY_CFG["mem_num_queries"]
    mem_layers: int = DEFAULT_RESIDUAL_MEMORY_CFG["mem_layers"]
    h_dim: int = DEFAULT_RESIDUAL_MEMORY_CFG["h_dim"]
    h_layers: int = DEFAULT_RESIDUAL_MEMORY_CFG["h_layers"]
    t_sampling: Literal["beta", "uniform"] = DEFAULT_RESIDUAL_MEMORY_CFG["t_sampling"]
    """Flow-time sampling for h: v_ref's beta schedule, or U(0, t_max) (see residual_memory.py)."""
    t_max: float = DEFAULT_RESIDUAL_MEMORY_CFG["t_max"]
    h_input: Literal["ref_hidden", "raw"] = DEFAULT_RESIDUAL_MEMORY_CFG["h_input"]
    """raw (AG): h reads o_t, state, a_tau itself; ref_hidden: h reads v_ref's action-token hiddens."""
    aug_k: int = DEFAULT_RESIDUAL_MEMORY_CFG["aug_k"]
    """AG action imagination: K imagined chunks per sample from v_ref (0 = off; AG uses 7)."""
    aug_label: Literal["binary", "distance"] = DEFAULT_RESIDUAL_MEMORY_CFG["aug_label"]
    """binary: dataset chunk y=+1, v_ref-imagined chunks y=-1; distance: -||a_i-a_0||^2, per-state normalised."""
    aug_sigma_y: float = DEFAULT_RESIDUAL_MEMORY_CFG["aug_sigma_y"]
    aug_cond: Literal["label", "mem"] = DEFAULT_RESIDUAL_MEMORY_CFG["aug_cond"]
    """D_aug condition: "label" = y (+1 dataset / -1 imagined) via AdaLN, memory as tokens;
    "mem" = dataset chunk conditioned on the real memory z, imagined chunks on a learned z_null."""
    aug_filter_score: Literal["ref_loss", "imag"] = DEFAULT_RESIDUAL_MEMORY_CFG["aug_filter_score"]
    """Key-frame score: ref_loss = v_ref's loss on the dataset chunk; imag = imagined-vs-demo distance."""
    aug_filter_power: float = DEFAULT_RESIDUAL_MEMORY_CFG["aug_filter_power"]
    """Key-frame filter: weight states by (score / batch mean)^p; 0 = off."""
    aug_keep_frac: float = DEFAULT_RESIDUAL_MEMORY_CFG["aug_keep_frac"]
    """Key-frame filter: keep only this top fraction of states per batch by weight; 1 = keep all."""
    mem_dropout: float = DEFAULT_RESIDUAL_MEMORY_CFG["mem_dropout"]
    """Prob. of replacing z by a learned z_null (enables contrastive memory guidance at inference)."""
    decision_weight: float = 1.0
    """Loss weight on decision frames (data config's decision_rule); 1 = off."""


class ResidualTrainer(DualBrainTrainer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._metrics = defaultdict(list)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(inputs)
        for k, v in outputs["metrics"].items():
            self._metrics[k].append(v)
        loss = outputs["loss"]
        return (loss, outputs) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        if "loss" in logs and self._metrics:
            logs.update({k: float(np.mean(v)) for k, v in self._metrics.items()})
            self._metrics.clear()
        super().log(logs, *args, **kwargs)


def main(config: ArgsConfig):
    train_dataset, data_cfg = build_train_dataset(
        dataset_paths=config.dataset_path,
        data_config=config.data_config,
        embodiment_tag=config.embodiment_tag,
        video_backend=config.video_backend,
        balance_dataset_weights=config.balance_dataset_weights,
        balance_trajectory_weights=config.balance_trajectory_weights,
        decision_weight=config.decision_weight,
    )
    assert getattr(data_cfg, "per_frame_vlm", False), "stage 2 needs a per_frame_vlm history config"
    num_frames = len(data_cfg.video_observation_indices)

    if config.cotrain:
        init_path = config.base_model_path
    else:
        assert config.vref_path, "--vref-path is required unless --cotrain"
        init_path = config.vref_path
    model = GR00TResidualMemory.from_reference(
        init_path,
        residual_memory_cfg=dict(
            num_frames=num_frames,
            mem_type=config.mem_type,
            mem_dim=config.mem_dim,
            mem_num_queries=config.mem_num_queries,
            mem_layers=config.mem_layers,
            h_dim=config.h_dim,
            h_layers=config.h_layers,
            t_sampling=config.t_sampling,
            t_max=config.t_max,
            cotrain=config.cotrain,
            uncond_loss_weight=config.uncond_loss_weight,
            mem_dropout=config.mem_dropout,
            h_input=config.h_input,
            aug_k=config.aug_k,
            aug_sigma_y=config.aug_sigma_y,
            aug_label=config.aug_label,
            aug_cond=config.aug_cond,
            aug_filter_score=config.aug_filter_score,
            aug_filter_power=config.aug_filter_power,
            aug_keep_frac=config.aug_keep_frac,
        ),
    )
    assert len(data_cfg.action_indices) == model.action_head.config.action_horizon
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[AG-residual{' cotrain' if config.cotrain else ''}] trainable {n_train/1e6:.2f}M / {n_all/1e6:.1f}M params; {num_frames} frames")

    training_args = TrainingArguments(
        output_dir=config.output_dir,
        run_name=None,
        remove_unused_columns=False,
        deepspeed="",
        gradient_checkpointing=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        dataloader_num_workers=config.dataloader_num_workers,
        dataloader_pin_memory=False,
        dataloader_prefetch_factor=4 if config.dataloader_num_workers > 0 else None,
        dataloader_persistent_workers=config.dataloader_num_workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10.0,
        num_train_epochs=300,
        max_steps=config.max_steps,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=5,
        report_to=config.report_to,
        seed=42,
        do_eval=False,
        ddp_find_unused_parameters=False,
        torch_compile_mode=None,
    )
    TrainRunner(
        train_dataset=train_dataset,
        model=model,
        training_args=training_args,
        trainer_cls=ResidualTrainer,
    ).train()


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    print(config)
    assert torch.cuda.is_available()
    main(config)
