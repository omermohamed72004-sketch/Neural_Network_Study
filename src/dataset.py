"""Phase 3 v2 Calibration-Paired In-RAM Dataset Loader, Fast Single-File Cache,
Leak-Free ContextScaler, PerCaseBalancedSampler, and Siamese PyTorch Dataset.

Key v2 upgrades (no Phase 2 rerun required):
  - Fast uncompressed single-file RAM cache (`processed_dir / "ram_cache_v2.npz"`).
  - Reserves the first `n_cal=3` chronological clean windows per case as the
    calibration block (`cal_waveforms`, `cal_bp`, `cal_features`) and keeps strictly
    post-calibration windows `windows[3:]` with recomputed `delta_map/sbp/dbp`,
    `time_since_cal_sec`, `ppg_amp_ratio`, and appended `cal_map_0/sbp_0/dbp_0`.
  - Returns paired `(wf_t, wf_0, ctx_t, ctx_0, target)` samples with synchronous 8s
    crops (random during train, center-cropped with all 3 cal windows at eval) and
    consistent ECG polarity flip across `wf_t[0]` and `wf_0[0]`.
  - `PerCaseBalancedSampler` caps training samples per case per epoch (default 64)
    so short and long surgeries contribute equally and Epoch-1 memorization is prevented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

CAL_BP_FEATURE_NAMES: tuple[str, ...] = ("cal_map_0", "cal_sbp_0", "cal_dbp_0")


def _is_log1p_feature(name: str, explicit_log1p: Sequence[str] | None = None) -> bool:
    if explicit_log1p is not None:
        return name in set(explicit_log1p)
    if name in {"ppg_amp_ratio", "cal_map_0", "cal_sbp_0", "cal_dbp_0", "vaso_active"}:
        return False
    return ("_rate_" in name) or (name in {"ppf20_ce_10s", "rftn_ce_10s", "ppg_amp", "time_since_cal_sec"})


def load_processed_dataset_to_ram(
    processed_dir: str | Path,
    n_cal: int = 3,
    window_sec: int = 10,
    cache_filename: str = "ram_cache_v2.npz",
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load calibration-paired Phase 3 v2 dataset into RAM, using fast single-file cache if present.

    If `processed_dir / cache_filename` exists (and `use_cache=True`), loads it directly in one
    uncompressed read. Otherwise builds it from `windows_index.parquet` + `cases/case_*.npz` and
    writes uncompressed `ram_cache_v2.npz` for fast reloads on subsequent runs.
    """
    proc_path = Path(processed_dir)
    cache_path = proc_path / cache_filename

    if use_cache and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {
                "waveforms": z["waveforms"],
                "cal_waveforms": z["cal_waveforms"],
                "cal_bp": z["cal_bp"],
                "cal_features": z["cal_features"],
                "features": z["features"],
                "feature_names": [str(x) for x in z["feature_names"].tolist()],
                "targets": z["targets"],
                "target_names": [str(x) for x in z["target_names"].tolist()],
                "abs_map": z["abs_map"],
                "t_start_sec": z["t_start_sec"],
                "fold": z["fold"],
                "caseid": z["caseid"],
                "case_local_idx": z["case_local_idx"],
                "case_ids_unique": z["case_ids_unique"],
                "subjectid": z["subjectid"],
                "vaso_active": z["vaso_active"],
            }

    index_path = proc_path / "windows_index.parquet"
    cases_dir = proc_path / "cases"

    if not index_path.exists():
        raise FileNotFoundError(f"Missing windows index parquet: {index_path}")
    if not cases_dir.exists():
        raise FileNotFoundError(f"Missing processed cases directory: {cases_dir}")

    index_df = pd.read_parquet(index_path)
    if len(index_df) == 0:
        raise ValueError(f"windows_index.parquet at {index_path} is empty.")

    case_groups = index_df.groupby("caseid", sort=False).indices
    valid_case_items: list[tuple[int, np.ndarray]] = []
    n_post_total = 0
    for cid_key, row_indices in case_groups.items():
        if len(row_indices) <= n_cal:
            continue
        valid_case_items.append((int(cid_key), np.asarray(row_indices, dtype=np.int64)))
        n_post_total += len(row_indices) - n_cal

    n_cases = len(valid_case_items)
    if n_cases == 0 or n_post_total == 0:
        raise ValueError(f"No cases with > {n_cal} clean windows found in {processed_dir}.")

    first_cid = valid_case_items[0][0]
    with np.load(cases_dir / f"case_{first_cid}.npz", allow_pickle=False) as z0:
        base_feature_names = [str(x) for x in z0["feature_names"].tolist()]
        target_names_all = [str(x) for x in z0["target_names"].tolist()]
        win_samples = int(z0["waveforms"].shape[2])
        if int(z0["waveforms"].shape[1]) != 2:
            raise ValueError(f"Expected 2 waveform channels [ECG, PPG], got {z0['waveforms'].shape[1]}.")

    expected_targets = ["delta_map", "delta_sbp", "delta_dbp"]
    if target_names_all[:3] != expected_targets:
        raise ValueError(
            f"Expected first 3 target columns to be {expected_targets}, got {target_names_all[:3]}."
        )

    for req_col in ("ppg_amp", "ppg_amp_ratio", "time_since_cal_sec"):
        if req_col not in base_feature_names:
            raise ValueError(f"Required feature '{req_col}' missing from Phase 2 shards.")
    ppg_amp_col = base_feature_names.index("ppg_amp")
    ppg_ratio_col = base_feature_names.index("ppg_amp_ratio")
    time_col = base_feature_names.index("time_since_cal_sec")

    feature_names = list(base_feature_names) + list(CAL_BP_FEATURE_NAMES)
    n_base_feat = len(base_feature_names)
    n_feat = len(feature_names)

    # Pre-allocate contiguous RAM arrays
    waveforms = np.empty((n_post_total, 2, win_samples), dtype=np.float16)
    cal_waveforms = np.empty((n_cases, n_cal, 2, win_samples), dtype=np.float16)
    cal_bp = np.empty((n_cases, 3), dtype=np.float32)
    cal_features = np.empty((n_cases, n_feat), dtype=np.float32)
    features = np.empty((n_post_total, n_feat), dtype=np.float32)
    targets = np.empty((n_post_total, 3), dtype=np.float32)
    abs_map = np.empty(n_post_total, dtype=np.float32)
    t_start_sec = np.empty(n_post_total, dtype=np.int32)
    fold = np.empty(n_post_total, dtype=np.int8)
    caseid_arr = np.empty(n_post_total, dtype=np.int32)
    case_local_idx = np.empty(n_post_total, dtype=np.int32)
    case_ids_unique = np.empty(n_cases, dtype=np.int32)
    subjectid_arr = np.empty(n_post_total, dtype=np.int64)
    vaso_active = np.empty(n_post_total, dtype=bool)

    idx_widx = index_df["window_idx"].to_numpy(dtype=np.int64)
    idx_tstart = index_df["t_start_sec"].to_numpy(dtype=np.int32)
    idx_dmap = index_df["delta_map"].to_numpy(dtype=np.float32)
    idx_map = index_df["map"].to_numpy(dtype=np.float32)
    idx_fold = index_df["fold"].to_numpy(dtype=np.int8)
    idx_vaso = index_df["vaso_active"].to_numpy(dtype=bool)
    idx_sid_raw = index_df["subjectid"].to_numpy()

    cursor = 0
    for c_local, (cid, row_idx) in enumerate(valid_case_items):
        w_idx = idx_widx[row_idx]
        shard_path = cases_dir / f"case_{cid}.npz"
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing processed shard for case {cid}: {shard_path}")

        with np.load(shard_path, allow_pickle=False) as z:
            shard_fnames = [str(x) for x in z["feature_names"].tolist()]
            if shard_fnames != base_feature_names:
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

            # Order chronologically by t_start_sec
            chron = np.argsort(z_tstart, kind="mergesort")
            wf_c = z_wf[chron].astype(np.float32, copy=False)
            feat_c = z_feat[chron].astype(np.float32, copy=True)
            tgt_c = z_tgt[chron].astype(np.float32, copy=False)
            tstart_c = z_tstart[chron].astype(np.int32, copy=False)
            vaso_c = z_vaso[chron].astype(bool, copy=False)

            if not np.all(np.isfinite(feat_c)):
                raise ValueError(f"Case {cid}: non-finite values found in scalar features.")

            # Per-window independent z-score normalization on ECG (ch 0) and PPG (ch 1)
            mean = wf_c.mean(axis=-1, keepdims=True)
            std = wf_c.std(axis=-1, keepdims=True)
            wf_norm = (wf_c - mean) / (std + 1e-6)
            if not np.all(np.isfinite(wf_norm)):
                raise ValueError(f"Case {cid}: non-finite values found after waveform normalization.")
            wf_f16 = wf_norm.astype(np.float16)

            # Reserve first n_cal=3 chronological clean windows as calibration block
            cal_waveforms[c_local] = wf_f16[:n_cal]
            raw_bp_cal = tgt_c[:n_cal, 3:6]  # [map, sbp, dbp]
            cal_bp_c = np.median(raw_bp_cal, axis=0).astype(np.float32)
            cal_bp[c_local] = cal_bp_c
            case_ids_unique[c_local] = np.int32(cid)

            t_cal_end = int(tstart_c[n_cal - 1]) + int(window_sec)
            cal_feat_base = np.median(feat_c[:n_cal], axis=0).astype(np.float32)
            cal_ppg_amp_0 = float(cal_feat_base[ppg_amp_col])
            cal_feat_base[time_col] = 0.0
            cal_feat_base[ppg_ratio_col] = 1.0
            cal_features[c_local, :n_base_feat] = cal_feat_base
            cal_features[c_local, n_base_feat:] = cal_bp_c

            # Strictly post-calibration rows: windows[n_cal:]
            n_post_c = int(len(tstart_c) - n_cal)
            sl = slice(cursor, cursor + n_post_c)
            post_tstart = tstart_c[n_cal:]
            new_time_since_cal = (post_tstart.astype(np.float64) - float(t_cal_end)).astype(np.float32)
            if not np.all(new_time_since_cal >= 0.0):
                raise AssertionError(
                    f"Case {cid}: non-causal post-calibration timestamp (min={new_time_since_cal.min()})."
                )

            post_feat_base = feat_c[n_cal:].copy()
            post_feat_base[:, time_col] = new_time_since_cal
            post_feat_base[:, ppg_ratio_col] = np.clip(
                post_feat_base[:, ppg_amp_col] / np.float32(max(cal_ppg_amp_0, 1e-6)),
                0.05,
                10.0,
            ).astype(np.float32)

            post_raw_bp = tgt_c[n_cal:, 3:6]  # [map, sbp, dbp]
            post_deltas = (post_raw_bp - cal_bp_c[None, :]).astype(np.float32)

            waveforms[sl] = wf_f16[n_cal:]
            features[sl, :n_base_feat] = post_feat_base
            features[sl, n_base_feat:] = cal_bp_c[None, :]
            targets[sl] = post_deltas
            abs_map[sl] = post_raw_bp[:, 0].astype(np.float32, copy=False)
            t_start_sec[sl] = post_tstart
            fold[sl] = np.int8(z_fold)
            caseid_arr[sl] = np.int32(cid)
            case_local_idx[sl] = np.int32(c_local)
            vaso_active[sl] = vaso_c[n_cal:]

            sid_int = int(float(idx_sid_raw[row_idx[0]]))
            subjectid_arr[sl] = np.int64(sid_int)
            cursor += n_post_c

    assert cursor == n_post_total

    payload: dict[str, Any] = {
        "waveforms": waveforms,
        "cal_waveforms": cal_waveforms,
        "cal_bp": cal_bp,
        "cal_features": cal_features,
        "features": features,
        "feature_names": feature_names,
        "targets": targets,
        "target_names": expected_targets,
        "abs_map": abs_map,
        "t_start_sec": t_start_sec,
        "fold": fold,
        "caseid": caseid_arr,
        "case_local_idx": case_local_idx,
        "case_ids_unique": case_ids_unique,
        "subjectid": subjectid_arr,
        "vaso_active": vaso_active,
    }

    if use_cache:
        # Uncompressed np.savez avoids multi-minute gzip overhead on 3 GB float16 waveforms
        np.savez(
            cache_path,
            waveforms=waveforms,
            cal_waveforms=cal_waveforms,
            cal_bp=cal_bp,
            cal_features=cal_features,
            features=features,
            feature_names=np.asarray(feature_names, dtype=str),
            targets=targets,
            target_names=np.asarray(expected_targets, dtype=str),
            abs_map=abs_map,
            t_start_sec=t_start_sec,
            fold=fold,
            caseid=caseid_arr,
            case_local_idx=case_local_idx,
            case_ids_unique=case_ids_unique,
            subjectid=subjectid_arr,
            vaso_active=vaso_active,
        )

    return payload


class ContextScaler:
    """Leak-free scalar feature scaler fit strictly on training fold indices.

    Applies log1p(clip(x, 0, None)) to skewed non-negative rate/time/concentration/amplitude
    features, standardizes to zero mean and unit std (falling back to std=1.0 for zero-variance
    columns so rare drugs never saturate to +10 at test time), and clips to [clip_min, clip_max].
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


class PerCaseBalancedSampler(Sampler[int]):
    """Draws up to `max_windows_per_case` random windows per training case each epoch.

    Equalizes short (~30 min) and long (~17 hr) surgeries and prevents Epoch-1 patient
    memorization on highly autocorrelated 10-second windows.
    """

    def __init__(
        self,
        caseids: np.ndarray,
        max_windows_per_case: int = 64,
        seed: int = 42,
    ) -> None:
        self.max_windows_per_case = int(max_windows_per_case)
        self.seed = int(seed)
        self._epoch = 0

        cids = np.asarray(caseids)
        unique_cids = np.unique(cids)
        self.case_to_positions: list[np.ndarray] = [
            np.flatnonzero(cids == cid).astype(np.int64) for cid in unique_cids
        ]
        self._length = int(sum(min(len(pos), self.max_windows_per_case) for pos in self.case_to_positions))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self._epoch)
        selected: list[np.ndarray] = []
        for pos in self.case_to_positions:
            if pos.size <= self.max_windows_per_case:
                selected.append(pos)
            else:
                selected.append(rng.choice(pos, size=self.max_windows_per_case, replace=False))

        all_idx = np.concatenate(selected, axis=0) if selected else np.empty(0, dtype=np.int64)
        shuffled = all_idx[rng.permutation(all_idx.size)]
        self._epoch += 1
        return iter(shuffled.tolist())


class VitalWindowDataset(Dataset):
    """Calibration-paired PyTorch Dataset returning `(wf_t, wf_0, ctx_t, ctx_0, target)`.

    - During `augment=True` (train):
        * Randomly picks 1 of the 3 calibration windows for `wf_0`.
        * Takes independent random synchronous 8s crops (`crop_samples=1000` of `1250`)
          for `wf_t` and `wf_0` (same crop across ECG and PPG to preserve PTT).
        * Random ECG polarity flip (`p=0.5`) applied consistently to BOTH `wf_t[0]` and `wf_0[0]`.
        * Independent per-channel amplitude scaling Uniform[0.9, 1.1] and Gaussian noise (`std=0.02`).
    - During `augment=False` (val/test):
        * Center-crops `1000` samples (`[125:1125]`) for `wf_t` `(2, 1000)`.
        * Returns all 3 center-cropped calibration windows `(3, 2, 1000)` for `wf_0`.
    """

    def __init__(
        self,
        waveforms: np.ndarray | None,
        cal_waveforms: np.ndarray | None,
        context_features: np.ndarray,
        cal_context_features: np.ndarray,
        targets: np.ndarray,
        case_local_idx: np.ndarray,
        indices: np.ndarray,
        augment: bool = False,
        crop_samples: int = 1000,
        ecg_flip_prob: float = 0.5,
        noise_std: float = 0.02,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
    ) -> None:
        self.waveforms = waveforms
        self.cal_waveforms = cal_waveforms
        self.context_features = context_features
        self.cal_context_features = cal_context_features
        self.targets = targets
        self.case_local_idx = case_local_idx
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = bool(augment)
        self.crop_samples = int(crop_samples)
        self.ecg_flip_prob = float(ecg_flip_prob)
        self.noise_std = float(noise_std)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = int(self.indices[idx])
        c_idx = int(self.case_local_idx[row])

        ctx_t = torch.from_numpy(np.asarray(self.context_features[row], dtype=np.float32))
        ctx_0 = torch.from_numpy(np.asarray(self.cal_context_features[c_idx], dtype=np.float32))
        tgt = torch.from_numpy(np.asarray(self.targets[row], dtype=np.float32))

        if self.waveforms is None or self.cal_waveforms is None:
            empty = torch.empty(0, dtype=torch.float32)
            return empty, empty, ctx_t, ctx_0, tgt

        full_len = int(self.waveforms.shape[-1])
        crop_len = min(self.crop_samples, full_len)
        max_off = full_len - crop_len

        if self.augment:
            k_cal = int(torch.randint(0, self.cal_waveforms.shape[1], (1,)).item())
            off_t = int(torch.randint(0, max_off + 1, (1,)).item()) if max_off > 0 else 0
            off_0 = int(torch.randint(0, max_off + 1, (1,)).item()) if max_off > 0 else 0

            wf_t = torch.from_numpy(
                self.waveforms[row, :, off_t : off_t + crop_len].astype(np.float32, copy=True)
            )
            wf_0 = torch.from_numpy(
                self.cal_waveforms[c_idx, k_cal, :, off_0 : off_0 + crop_len].astype(np.float32, copy=True)
            )

            # 1. Consistent ECG polarity flip across BOTH wf_t[0] and wf_0[0] (channel 0 only)
            if self.ecg_flip_prob > 0.0 and torch.rand(1).item() < self.ecg_flip_prob:
                wf_t[0] = -wf_t[0]
                wf_0[0] = -wf_0[0]

            # 2. Independent per-channel amplitude scaling Uniform[scale_min, scale_max]
            if self.scale_max > self.scale_min:
                wf_t = wf_t * torch.empty((2, 1), dtype=torch.float32).uniform_(
                    self.scale_min, self.scale_max
                )
                wf_0 = wf_0 * torch.empty((2, 1), dtype=torch.float32).uniform_(
                    self.scale_min, self.scale_max
                )

            # 3. Mild additive Gaussian noise
            if self.noise_std > 0.0:
                wf_t = wf_t + torch.randn_like(wf_t) * self.noise_std
                wf_0 = wf_0 + torch.randn_like(wf_0) * self.noise_std

            return wf_t, wf_0, ctx_t, ctx_0, tgt

        # Deterministic eval mode: center crop [125:1125] and all 3 calibration windows (3, 2, 1000)
        off_c = max_off // 2
        wf_t = torch.from_numpy(
            self.waveforms[row, :, off_c : off_c + crop_len].astype(np.float32, copy=True)
        )
        wf_0 = torch.from_numpy(
            self.cal_waveforms[c_idx, :, :, off_c : off_c + crop_len].astype(np.float32, copy=True)
        )
        return wf_t, wf_0, ctx_t, ctx_0, tgt
