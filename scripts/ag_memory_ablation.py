"""Memory ablation for the AG residual memory model: does h's loss gain come from memory?

For sampled (episode, t) steps, with the SAME flow noise and time across conditions, measures the
flow-matching loss of:
  ref        v_ref alone (h = 0)
  real       v_ref + h(hidden_ref, tau, z(real history window))
  hist=cur   history slots replaced by the current frame's features (in-distribution "no past",
             like the first step of an episode)
  shuffled   z taken from another sample of the same task (wrong episode's memory)
  zero_z     z = 0
gain(cond) = ref - cond. If memory matters, gain(real) >> gain(hist=cur) ~ gain(shuffled).
Reported overall and split by episode phase (memory-free vs memory-dependent part).

Preprocessing is eval mode (center crop, no color jitter); normalisation uses the checkpoint's own
metadata.json, exactly like serving.

  python scripts/ag_memory_ablation.py --model-path <ckpt> \
      --dataset observe=<mirror dir> --dataset cover=<mirror dir> [--num-samples 1024]
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.data import DataLoader, Dataset


from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.schema import DatasetMetadata, EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.model.residual_memory import GR00TResidualMemory
from gr00t.model.transforms import DefaultDataCollator, GR00TTransform

TASKS = {
    # data config, memory-phase predicate on (t, episode length)
    "observe": ("rmbench_observe_history", lambda t, n: t >= 45),  # target hidden from ~frame 44
    "cover": ("rmbench_cover_history", lambda t, n: t >= 0.58 * n),  # uncovering starts ~594/1020
}
CONDS = ["ref", "real", "hist=cur", "shuffled", "zero_z"]


@dataclass
class Args:
    model_path: str
    dataset: list[str] = field(default_factory=list)
    """task=path pairs, task in {observe, cover}."""
    num_samples: int = 1024
    batch_size: int = 32
    noise_draws: int = 2
    num_workers: int = 8
    seed: int = 0
    out: str = ""


class Steps(Dataset):
    def __init__(self, ds, tf, steps):
        self.ds, self.tf, self.steps = ds, tf, steps

    def __len__(self):
        return len(self.steps)

    def __getitem__(self, i):
        traj, t = self.steps[i]
        return self.tf(self.ds.get_step_data(traj, t))


def build(task, path, meta, n, rng):
    dc = load_data_config(TASKS[task][0])
    tf = dc.transform()
    tf.set_metadata(meta)
    tf.eval()
    for t in tf.transforms:  # keep action targets (GR00TTransform drops them in eval mode)
        if isinstance(t, GR00TTransform):
            t.training = True
    ds = LeRobotSingleDataset(path, dc.modality_config(), EmbodimentTag("new_embodiment"),
                              video_backend="torchvision_av")
    lens = dict(zip(ds.trajectory_ids, ds.trajectory_lengths))
    idx = rng.choice(len(ds.all_steps), size=min(n, len(ds.all_steps)), replace=False)
    steps = [ds.all_steps[i] for i in idx]
    phase = np.array([TASKS[task][1](t, lens[traj]) for traj, t in steps])
    return Steps(ds, tf, steps), phase


@torch.no_grad()
def losses(model, batch, gen):
    m = model
    backbone_inputs, action_inputs = m.prepare_input(batch)
    feats, mask = m._encode(backbone_inputs)
    cur, cur_mask = feats[:, -1], (None if mask is None else mask[:, -1])
    ah, emb = m.action_head, action_inputs.embodiment_id
    state_features = ah.state_encoder(action_inputs.state, emb)
    B = feats.shape[0]

    T = feats.shape[1]
    feats_cur = cur[:, None].expand(-1, T, -1, -1)
    mask_cur = None if mask is None else cur_mask[:, None].expand(-1, T, -1)
    z_real = m._memory(feats, mask)
    zs = {
        "real": z_real,
        "hist=cur": m._memory(feats_cur, mask_cur),
        "shuffled": z_real.roll(1, dims=0),
        "zero_z": torch.zeros_like(z_real),
    }

    actions = action_inputs.action
    msk = action_inputs.action_mask.float()
    out = {c: torch.zeros(B, device=feats.device) for c in CONDS}
    for _ in range(gen["draws"]):
        noise = torch.randn(actions.shape, generator=gen["g"], device="cpu").to(actions)
        beta = torch.distributions.Beta(torch.tensor(float(ah.config.noise_beta_alpha)),
                                        torch.tensor(float(ah.config.noise_beta_beta)))
        s = beta.sample([B])  # same as FlowmatchingActionHead.sample_time, in fp32
        t = ((ah.config.noise_s - s) / ah.config.noise_s).to(actions)[:, None, None]
        noisy = (1 - t) * noise + t * actions
        target = (actions - noise).float()
        t_disc = (t[:, 0, 0] * ah.num_timestep_buckets).long()
        v_ref, hidden = m._ref_velocity(cur, cur_mask, state_features, noisy, t_disc, emb)
        per = lambda v: (((v - target) ** 2) * msk).sum((1, 2)) / msk.sum((1, 2))
        out["ref"] += per(v_ref.float())
        for c, z in zs.items():
            out[c] += per(v_ref.float() + m.residual_head(hidden, t_disc, z).float())
    return {c: (v / gen["draws"]).cpu().numpy() for c, v in out.items()}


def report(name, res, phase):
    rows = []
    for label, sel in [("all", np.ones_like(phase, bool)), ("memory-free phase", ~phase), ("memory phase", phase)]:
        if sel.sum() == 0:
            continue
        ref = res["ref"][sel].mean()
        g = {c: ref - res[c][sel].mean() for c in CONDS[1:]}
        # memory effect = gain(real) - gain(control) = loss(control) - loss(real), as % of ref,
        # with a paired bootstrap 95% CI over sampled steps
        rng, n = np.random.default_rng(0), int(sel.sum())
        eff = {}
        for c in CONDS[2:]:
            d = (res[c][sel] - res["real"][sel]) / ref
            bs = [d[rng.integers(0, n, n)].mean() for _ in range(1000)]
            eff[c] = (d.mean(), *np.percentile(bs, [2.5, 97.5]))
        rows.append((label, n, ref, g, eff))
        print(f"[{name}] {label:18s} n={n:4d} ref_loss={ref:.5f}\n"
              f"    gain vs v_ref (% of ref loss): " + "  ".join(f"{c}={100 * g[c] / ref:6.2f}" for c in CONDS[1:]) + "\n"
              f"    memory effect real-vs-control (% of ref loss, 95% CI): "
              + "  ".join(f"{c}: {100 * m:5.2f} [{100 * lo:5.2f},{100 * hi:5.2f}]" for c, (m, lo, hi) in eff.items()))
    return rows


def main(a: Args):
    torch.manual_seed(a.seed)
    model = GR00TResidualMemory.from_pretrained(a.model_path, torch_dtype=torch.bfloat16).cuda().eval()
    meta = DatasetMetadata.model_validate(
        json.load(open(Path(a.model_path) / "experiment_cfg" / "metadata.json"))["new_embodiment"])
    rng = np.random.default_rng(a.seed)
    gen = {"g": torch.Generator().manual_seed(a.seed), "draws": a.noise_draws}
    summary = {}
    for spec in a.dataset:
        task, path = spec.split("=", 1)
        steps, phase = build(task, path, meta, a.num_samples, rng)
        dl = DataLoader(steps, batch_size=a.batch_size, num_workers=a.num_workers,
                        collate_fn=DefaultDataCollator(), shuffle=False)
        res = {c: [] for c in CONDS}
        for bi, batch in enumerate(dl):
            if bi == 0:
                px = next((v for k, v in batch.items() if "pixel_values" in k), None)
                if px is not None:
                    print(f"[{task}] pixel channel means (R,G,B): {px.float().mean((0, 2, 3)).tolist()}")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                r = losses(model, batch, gen)
            for c in CONDS:
                res[c].append(r[c])
            print(f"[{task}] batch {bi + 1}/{len(dl)}", flush=True)
        res = {c: np.concatenate(v) for c, v in res.items()}
        summary[task] = report(f"{task}:{Path(path).name}", res, phase)
        if a.out:
            np.savez(f"{a.out}_{task}.npz", phase=phase, **{c.replace("=", "_"): v for c, v in res.items()})


if __name__ == "__main__":
    main(tyro.cli(Args))
