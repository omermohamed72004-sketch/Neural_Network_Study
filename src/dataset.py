"""Phase 3 Fast In-RAM Dataset Loader, Leak-Free ContextScaler, and PyTorch Dataset.

Loads all processed Phase 2 per-case `.npz` shards into contiguous RAM arrays once
(waveforms per-window z-score normalized and stored as float16 `(N_total, 2, 1250)`,
~3 GB for 604k windows), eliminating disk I/O bottlenecks on Colab A100.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DEFAULT_LOG1P_PATTERNS: tuple[str, ...] = (
    "_rate_",
    "ppf20_ce_10s",
    "rftn_ce_10s",
    "ppg_amp",
    "time_since_cal_sec",
)


def _is_log1p_feature(name: str, explicit_log1p: Sequence[str] | None = None) -> bool:
    if explicit_log1p is not None:
        return name in set(explicit_log1p)
    if name == "ppg_amp_ratio":
        return False
    return ("_rate_" in name) or (name in {"ppf20_ce_10s", "rftn_ce_10s", "ppg_amp", "time_since_cal_sec"})


def load_processed_dataset_to_ram(
    processed_dir: str | Path,
) -> dict[str, Any]:
    """Load windows_index.parquet and all processed case .npz shards into contiguous RAM arrays.

    - Z-score normalizes each ECG and PPG window independently (`(x - mean) / (std + 1e-6)`)
      in float32, then stores waveforms in float16 `(N_total, 2, 1250)` to minimize RAM usage.
    - Strictly verifies row-by-row alignment between windows_index.parquet and every `.npz` shard.
    """
    proc_path = Path(processed_dir)
    index_path = proc_path / "windows_index.parquet"
    cases_dir = proc_path / "cases"

    if not index_path.exists():
        raise FileNotFoundError(f"Missing windows index parquet: {index_path}")
    if not cases_dir.exists():
        raise FileNotFoundError(f"Missing processed cases directory: {cases_dir}")

    index_df = pd.read_parquet(index_path)
    n_total = len(index_df)
    if n_total == 0:
        raise ValueError(f"windows_index.parquet at {index_path} is empty.")

    case_groups = index_df.groupby("caseid", sort=False).indices
    first_cid = int(next(iter(case_groups.keys())))
    first_shard_path = cases_dir / f"case_{first_cid}.npz"
    with np.load(first_shard_path, allow_pickle=False) as z0:
        feature_names = [str(x) for x in z0["feature_names"].tolist()]
        target_names_all = [str(x) for x in z0["target_names"].tolist()]
        win_samples = int(z0["waveforms"].shape[2])
        n_channels = int(z0["waveforms"].shape[1])
        if n_channels != 2:
            raise ValueError(f"Expected 2 waveform channels [ECG, PPG], got {n_channels}.")

    n_features = len(feature_names)
    expected_targets = ["delta_map", "delta_sbp", "delta_dbp"]
    if target_names_all[:3] != expected_targets:
        raise ValueError(
            f"Expected first 3 target columns to be {expected_targets}, got {target_names_all[:3]}."
        )

    # Pre-allocate contiguous RAM arrays (avoids 2x memory spike during concatenation)
    waveforms = np.empty((n_total, 2, win_samples), dtype=np.float16)
    features = np.empty((n_total, n_features), dtype=np.float32)
    targets = np.empty((n_total, 3), dtype=np.float32)
    abs_map = np.empty(n_total, dtype=np.float32)
    t_start_sec = np.empty(n_total, dtype=np.int32)
    fold = np.empty(n_total, dtype=np.int8)
    caseid_arr = np.empty(n_total, dtype=np.int32)
    subjectid_arr = np.empty(n_total, dtype=np.int64)
    vaso_active = np.empty(n_total, dtype=bool)

    idx_widx = index_df["window_idx"].to_numpy(dtype=np.int64)
    idx_tstart = index_df["t_start_sec"].to_numpy(dtype=np.int32)
    idx_dmap = index_df["delta_map"].to_numpy(dtype=np.float32)
    idx_map = index_df["map"].to_numpy(dtype=np.float32)
    idx_fold = index_df["fold"].to_numpy(dtype=np.int8)
    idx_vaso = index_df["vaso_active"].to_numpy(dtype=bool)
    idx_sid_raw = index_df["subjectid"].to_numpy()

    for cid_key, row_indices in case_groups.items():
        cid = int(cid_key)
        row_idx = np.asarray(row_indices, dtype=np.int64)
        w_idx = idx_widx[row_idx]
        shard_path = cases_dir / f"case_{cid}.npz"
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing processed shard for case {cid}: {shard_path}")

        with np.load(shard_path, allow_pickle=False) as z:
            shard_fnames = [str(x) for x in z["feature_names"].tolist()]
            if shard_fnames != feature_names:
                raise ValueError(f"Case {cid}: feature_names mismatch vs first shard.")

            z_wf = z["waveforms"]
            z_feat = z["features"]
            z_tgt = z["targets"]
            z_tstart = z["t_start_sec"]
            z_vaso = z["vaso_active"]
            z_fold = int(z["fold"].item())

            if len(row_idx) != z_wf.shape[0]:
                raise ValueError(
                    f"Case {cid}: parquet row count ({len(row_idx)}) != shard windows ({z_wf.shape[0]})."
                )
            if not np.array_equal(z_tstart[w_idx], idx_tstart[row_idx]):
                raise ValueError(f"Case {cid}: t_start_sec alignment mismatch vs parquet index.")
            if not np.allclose(z_tgt[w_idx, 0], idx_dmap[row_idx], atol=1e-4, rtol=1e-4):
                raise ValueError(f"Case {cid}: delta_map alignment mismatch vs parquet index.")
            if not np.allclose(z_tgt[w_idx, 3], idx_map[row_idx], atol=1e-4, rtol=1e-4):
                raise ValueError(f"Case {cid}: abs map alignment mismatch vs parquet index.")
            if not np.array_equal(z_vaso[w_idx], idx_vaso[row_idx]):
                raise ValueError(f"Case {cid}: vaso_active alignment mismatch vs parquet index.")
            if not np.all(idx_fold[row_idx] == z_fold):
                raise ValueError(f"Case {cid}: fold mismatch between shard ({z_fold}) and parquet.")

            # Per-window independent z-score normalization on ECG (ch 0) and PPG (ch 1)
            wf_f32 = z_wf[w_idx].astype(np.float32, copy=False)
            mean = wf_f32.mean(axis=-1, keepdims=True)
            std = wf_f32.std(axis=-1, keepdims=True)
            wf_norm = (wf_f32 - mean) / (std + 1e-6)
            if not np.all(np.isfinite(wf_norm)):
                raise ValueError(f"Case {cid}: non-finite values found after waveform normalization.")

            feat_case = z_feat[w_idx].astype(np.float32, copy=False)
            if not np.all(np.isfinite(feat_case)):
                raise ValueError(f"Case {cid}: non-finite values found in scalar features.")

            waveforms[row_idx] = wf_norm.astype(np.float16)
            features[row_idx] = feat_case
            targets[row_idx] = z_tgt[w_idx, :3].astype(np.float32, copy=False)
            abs_map[row_idx] = z_tgt[w_idx, 3].astype(np.float32, copy=False)
            t_start_sec[row_idx] = z_tstart[w_idx].astype(np.int32, copy=False)
            fold[row_idx] = np.int8(z_fold)
            caseid_arr[row_idx] = np.int32(cid)
            vaso_active[row_idx] = z_vaso[w_idx].astype(bool, copy=False)

            sids_case = idx_sid_raw[row_idx]
            subjectid_arr[row_idx] = np.asarray([int(float(s)) for s in sids_case], dtype=np.int64)

    return {
        "waveforms": waveforms,
        "features": features,
        "feature_names": feature_names,
        "targets": targets,
        "target_names": expected_targets,
        "abs_map": abs_map,
        "t_start_sec": t_start_sec,
        "fold": fold,
        "caseid": caseid_arr,
        "subjectid": subjectid_arr,
        "vaso_active": vaso_active,
    }


class ContextScaler:
    """Leak-free scalar feature scaler fit strictly on training fold indices.

    Applies log1p(clip(x, 0, None)) to skewed non-negative rate/time/concentration/amplitude
    features, standardizes to zero mean and unit std (std floored at 1e-6), and clips to
    [clip_min, clip_max].
    """

    def __init__(
        self,
        all_feature_names: Sequence[str],
        selected_features: Sequence[str],
        log1p_features: Sequence[str] | None = None,
        clip_min: float = -10.0,
        clip_max: float = 10.0,
    ) -> None:
        self.all_feature_names = [str(x) for x in all_feature_names]
        self.selected_features = [str(x) for x in selected_features]
        name_to_idx = {name: i for i, name in enumerate(self.all_feature_names)}
        missing = [f for f in self.selected_features if f not in name_to_idx]
        if missing:
            raise ValueError(f"Selected features missing from dataset: {missing}")

        self.col_indices = [name_to_idx[f] for f in self.selected_features]
        self.log1p_mask = np.asarray(
            [_is_log1p_feature(f, explicit_log1p=log1p_features) for f in self.selected_features],
            dtype=bool,
        )
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def _preprocess(self, X_full: np.ndarray) -> np.ndarray:
        x = np.asarray(X_full[:, self.col_indices], dtype=np.float64).copy()
        if np.any(self.log1p_mask):
            x[:, self.log1p_mask] = np.log1p(np.clip(x[:, self.log1p_mask], 0.0, None))
        return x

    def fit(self, X_full: np.ndarray, train_indices: np.ndarray | None = None) -> "ContextScaler":
        X_train = X_full if train_indices is None else X_full[train_indices]
        x_proc = self._preprocess(X_train)
        if not np.all(np.isfinite(x_proc)):
            raise ValueError("Non-finite values encountered while fitting ContextScaler.")
        self.mean = np.mean(x_proc, axis=0).astype(np.float32)
        raw_std = np.std(x_proc, axis=0)
        self.std = np.where(raw_std < 1e-6, 1.0, raw_std).astype(np.float32)
        return self

    def transform(self, X_full: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("ContextScaler must be fit before calling transform().")
        x_proc = self._preprocess(X_full)
        scaled = (x_proc - self.mean.astype(np.float64)) / self.std.astype(np.float64)
        scaled = np.clip(scaled, self.clip_min, self.clip_max).astype(np.float32)
        if not np.all(np.isfinite(scaled)):
            raise ValueError("Non-finite values produced by ContextScaler.transform().")
        return scaled

    def fit_transform(self, X_full: np.ndarray, train_indices: np.ndarray | None = None) -> np.ndarray:
        self.fit(X_full, train_indices=train_indices)
        return self.transform(X_full if train_indices is None else X_full[train_indices])

    def to_dict(self) -> dict[str, Any]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Cannot serialize an unfitted ContextScaler.")
        return {
            "all_feature_names": list(self.all_feature_names),
            "selected_features": list(self.selected_features),
            "log1p_features": [
                f for f, flag in zip(self.selected_features, self.log1p_mask.tolist()) if flag
            ],
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "mean": [float(v) for v in self.mean.tolist()],
            "std": [float(v) for v in self.std.tolist()],
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "ContextScaler":
        scaler = cls(
            all_feature_names=state["all_feature_names"],
            selected_features=state["selected_features"],
            log1p_features=state["log1p_features"],
            clip_min=float(state["clip_min"]),
            clip_max=float(state["clip_max"]),
        )
        scaler.mean = np.asarray(state["mean"], dtype=np.float32)
        scaler.std = np.asarray(state["std"], dtype=np.float32)
        return scaler


class VitalWindowDataset(Dataset):
    """PyTorch Dataset indexing into shared in-RAM waveform, context, and target arrays.

    Applies training-only augmentations when `augment=True`:
      - Random ECG polarity flip (p=0.5, channel 0 only)
      - Random amplitude scaling Uniform[scale_min, scale_max] per channel
      - Mild additive Gaussian noise (std=noise_std)
    """

    def __init__(
        self,
        waveforms: np.ndarray | None,
        context_features: np.ndarray,
        targets: np.ndarray,
        indices: np.ndarray,
        augment: bool = False,
        ecg_flip_prob: float = 0.5,
        noise_std: float = 0.02,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
    ) -> None:
        self.waveforms = waveforms
        self.context_features = context_features
        self.targets = targets
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = bool(augment)
        self.ecg_flip_prob = float(ecg_flip_prob)
        self.noise_std = float(noise_std)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = int(self.indices[idx])
        ctx = torch.from_numpy(np.asarray(self.context_features[row], dtype=np.float32))
        tgt = torch.from_numpy(np.asarray(self.targets[row], dtype=np.float32))

        if self.waveforms is None:
            wf = torch.empty(0, dtype=torch.float32)
            return wf, ctx, tgt

        wf = torch.from_numpy(self.waveforms[row].astype(np.float32, copy=True))
        if self.augment:
            # 1. Random ECG polarity flip (channel 0 ONLY)
            if self.ecg_flip_prob > 0.0 and torch.rand(1).item() < self.ecg_flip_prob:
                wf[0] = -wf[0]
            # 2. Random per-channel amplitude scaling Uniform[scale_min, scale_max]
            if self.scale_max > self.scale_min:
                scales = torch.empty((2, 1), dtype=torch.float32).uniform_(
                    self.scale_min, self.scale_max
                )
                wf = wf * scales
            # 3. Mild additive Gaussian noise
            if self.noise_std > 0.0:
                wf = wf + torch.randn_like(wf) * self.noise_std

        return wf, ctx, tgt
