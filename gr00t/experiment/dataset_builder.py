"""Build the training dataset from one or several LeRobot datasets.

``data_config`` may list one config for all datasets, or one per dataset (comma separated, same
order as ``dataset_paths``) -- e.g. the RMBench mix where Observe & Pick Up and Cover Blocks need
different history windows. Per-dataset configs must agree on everything that shapes a batch.
"""

import os

import numpy as np

from gr00t.data.dataset import LeRobotMixtureDataset, LeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import BaseDataConfig, load_data_config

_SHAPE_ATTRS = ("action_indices", "observation_indices", "video_keys", "state_keys", "action_keys")


def load_data_configs(data_config: str, num_datasets: int) -> list[BaseDataConfig]:
    names = data_config.split(",")
    if len(names) not in (1, num_datasets):
        raise ValueError(
            f"--data-config lists {len(names)} configs for {num_datasets} datasets; "
            "give one config, or one per dataset."
        )
    cfgs = [load_data_config(n) for n in names]
    for name, other in zip(names[1:], cfgs[1:]):
        for attr in _SHAPE_ATTRS:
            if getattr(other, attr) != getattr(cfgs[0], attr):
                raise ValueError(f"{name}.{attr} differs from {names[0]}'s")
        hist = lambda c: len(getattr(c, "video_observation_indices", c.observation_indices))
        if hist(other) != hist(cfgs[0]):
            raise ValueError(f"{name}: video window length differs from {names[0]}'s")
    if len(cfgs) == 1:
        cfgs = cfgs * num_datasets
    return cfgs


def _grasp_intervals(gripper: np.ndarray) -> list[tuple[int, int]]:
    """(close, open) frame pairs over both grippers, time-sorted; gripper action < 0.5 = closed."""
    iv = []
    for arm in range(gripper.shape[1]):
        ch = np.flatnonzero(np.diff((gripper[:, arm] < 0.5).astype(int))) + 1
        iv += [(int(ch[i]), int(ch[i + 1]) if i + 1 < len(ch) else len(gripper)) for i in range(0, len(ch), 2)]
    return sorted(iv)


def decision_mask(rule: str, gripper: np.ndarray) -> np.ndarray:
    """Frames where the next action depends on memory (the "which object/lid next" choice).

    cover:   the approach before each of the 3 uncover grasps (grasps 4-6), i.e. from releasing
             the previous lid to closing on the next one.
    observe: from the target being hidden (~frame 45) to closing on the picked object.
    """
    n = len(gripper)
    mask = np.zeros(n, bool)
    iv = _grasp_intervals(gripper)
    if rule == "cover":
        if len(iv) < 6:
            return mask
        for k in (3, 4, 5):
            mask[iv[k - 1][1] : iv[k][0]] = True
    elif rule == "observe":
        if not iv:
            return mask
        mask[45 : iv[0][0]] = True
    else:
        raise ValueError(rule)
    return mask


class _KeepSampleWeight:
    """Wraps a dataset's transforms: pulls `sample_weight` out before them, puts it back after
    (GR00TTransform rebuilds the dict and would drop it). Everything else is forwarded."""

    def __init__(self, tf):
        self.tf = tf

    def __call__(self, data):
        w = data.pop("sample_weight")
        out = self.tf(data)
        out["sample_weight"] = np.asarray(w, dtype=np.float32)
        return out

    def __getattr__(self, name):
        return getattr(self.tf, name)


class DecisionWeightedDataset(LeRobotSingleDataset):
    """Adds a per-step loss weight: `decision_weight` on decision frames (see decision_mask), 1
    elsewhere. Frames are labelled from the recorded gripper actions (dims 6 and 13)."""

    def __init__(self, *args, decision_rule: str, decision_weight: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.transforms = _KeepSampleWeight(self.transforms)
        self._decision = {}
        n_dec = n_all = 0
        for tid in self.trajectory_ids:
            a = np.stack(self.get_trajectory_data(tid)["action"].values)
            m = decision_mask(decision_rule, a[:, [6, 13]])
            self._decision[tid] = m
            n_dec += m.sum()
            n_all += len(m)
        self.decision_weight = decision_weight
        print(f"[decision weighting] {self.dataset_name}: rule={decision_rule} "
              f"{n_dec}/{n_all} frames ({100 * n_dec / n_all:.1f}%) weighted x{decision_weight}")

    def get_step_data(self, trajectory_id, base_index):
        data = super().get_step_data(trajectory_id, base_index)
        m = self._decision[trajectory_id]
        data["sample_weight"] = self.decision_weight if base_index < len(m) and m[base_index] else 1.0
        return data



def _prune_unused_modalities(dataset: LeRobotSingleDataset, cfg: BaseDataConfig) -> None:
    """Keep only the video/state/action keys the data config reads in the dataset's metadata.

    The mixture requires identical modality metadata across datasets; original RMBench dirs
    list different extra camera views (e.g. head_camera_trace_rgb) that training never loads.
    Only the in-memory metadata is changed; nothing is written to the dataset directory."""
    used = {
        "video": {k.split(".", 1)[1] for k in cfg.video_keys},
        "state": {k.split(".", 1)[1] for k in cfg.state_keys},
        "action": {k.split(".", 1)[1] for k in cfg.action_keys},
    }
    mods = dataset.metadata.modalities
    for modality, keys in used.items():
        full = getattr(mods, modality)
        setattr(mods, modality, {k: v for k, v in full.items() if k in keys})
    stats = dataset.metadata.statistics
    for modality in ("state", "action"):
        full = getattr(stats, modality)
        setattr(stats, modality, {k: v for k, v in full.items() if k in used[modality]})

def build_train_dataset(
    dataset_paths: list[str],
    data_config: str,
    embodiment_tag: str,
    video_backend: str,
    balance_dataset_weights: bool = True,
    balance_trajectory_weights: bool = True,
    decision_weight: float = 1.0,
):
    """Returns (train_dataset, data_config_cls of the first dataset).

    decision_weight > 1 adds a `sample_weight` per step (decision frames up-weighted); needs data
    configs with a `decision_rule` attribute."""
    tag = EmbodimentTag(embodiment_tag)
    cfgs = load_data_configs(data_config, len(dataset_paths))
    datasets = []
    for path, cfg in zip(dataset_paths, cfgs):
        assert os.path.exists(path), f"Dataset path {path} does not exist"
        kwargs = dict(
            dataset_path=path,
            modality_configs=cfg.modality_config(),
            transforms=cfg.transform(),
            embodiment_tag=tag,
            video_backend=video_backend,
        )
        if decision_weight != 1.0:
            rule = getattr(cfg, "decision_rule", None)
            assert rule, f"{type(cfg).__name__} has no decision_rule"
            datasets.append(DecisionWeightedDataset(**kwargs, decision_rule=rule, decision_weight=decision_weight))
        else:
            datasets.append(LeRobotSingleDataset(**kwargs))
    if len(datasets) == 1:
        return datasets[0], cfgs[0]
    for d, cfg in zip(datasets, cfgs):
        _prune_unused_modalities(d, cfg)
    mixture = LeRobotMixtureDataset(
        data_mixture=[(d, 1.0) for d in datasets],
        mode="train",
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=42,
        metadata_config={"percentile_mixing_method": "weighted_average"},
    )
    print(f"Loaded {len(datasets)} datasets: {dataset_paths}")
    return mixture, cfgs[0]
