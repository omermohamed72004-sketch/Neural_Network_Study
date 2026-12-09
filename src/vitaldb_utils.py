"""Core Phase 1 utilities for VitalDB metadata auditing, anti-aliased resampling,
timeline synchronization, deterministic pilot cohort selection, shard I/O, and
diagnostic plotting.

Constraint: Never invent or assume VitalDB track names. All NIBP and drug/pump
tracks are discovered dynamically from VitalDB's /trks index (trks.csv).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import signal


# ---------------------------------------------------------------------------
# Configuration & Metadata I/O
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_or_fetch_metadata(
    cases_url: str,
    trks_url: str,
    cases_csv: str | Path,
    trks_csv: str | Path,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached VitalDB cases/trks CSVs or download and cache them via pandas."""
    cases_path = Path(cases_csv)
    trks_path = Path(trks_csv)
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    trks_path.parent.mkdir(parents=True, exist_ok=True)

    if force_refresh or not cases_path.exists():
        print(f"Downloading VitalDB cases metadata from {cases_url} ...")
        cases_df = pd.read_csv(cases_url)
        cases_df.to_csv(cases_path, index=False)
        print(f"Cached {len(cases_df):,} rows to {cases_path}")
    else:
        print(f"Loading cached cases metadata from {cases_path}")
        cases_df = pd.read_csv(cases_path)

    if force_refresh or not trks_path.exists():
        print(f"Downloading VitalDB track index from {trks_url} ...")
        trks_df = pd.read_csv(trks_url)
        trks_df.to_csv(trks_path, index=False)
        print(f"Cached {len(trks_df):,} rows to {trks_path}")
    else:
        print(f"Loading cached track index from {trks_path}")
        trks_df = pd.read_csv(trks_path)

    return cases_df, trks_df


# ---------------------------------------------------------------------------
# Dynamic Track Discovery (No Hardcoded/Assumed Drug or NIBP Track Names)
# ---------------------------------------------------------------------------


def _match_keywords_ci(tnames: Sequence[str], keywords: Sequence[str]) -> list[str]:
    """Return sorted unique track names matching any keyword case-insensitively."""
    kw_lower = [k.lower() for k in keywords]
    matched = [t for t in tnames if any(k in t.lower() for k in kw_lower)]
    return sorted(set(matched))


def discover_tracks(trks_df: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, Any]:
    """Dynamically discover available VitalDB track names from trks_df.

    Never invents or assumes track names: every returned NIBP and drug/pump
    track name is observed verbatim in trks_df['tname'].
    """
    if "tname" not in trks_df.columns:
        raise ValueError("trks_df must contain a 'tname' column.")

    all_tnames = sorted(trks_df["tname"].dropna().astype(str).unique().tolist())
    all_tnames_set = set(all_tnames)

    tracks_cfg = config["tracks"]
    core_cfg = tracks_cfg["core"]
    core_map = {
        "ecg": str(core_cfg["ecg"]),
        "pleth": str(core_cfg["pleth"]),
        "art": str(core_cfg["art"]),
    }
    core_presence = {k: (v in all_tnames_set) for k, v in core_map.items()}

    # NIBP tracks matching prefix (e.g. Solar8000/NIBP_*)
    nibp_prefix = str(tracks_cfg.get("nibp_prefix", "Solar8000/NIBP_"))
    nibp_prefix_lower = nibp_prefix.lower()
    if tracks_cfg.get("explicit_nibp_tracks"):
        nibp_tracks = [t for t in tracks_cfg["explicit_nibp_tracks"] if t in all_tnames_set]
    else:
        nibp_tracks = sorted(t for t in all_tnames if t.lower().startswith(nibp_prefix_lower))

    # All vasoactive / anaesthetic / pump tracks matching audit keywords
    audit_keywords = list(tracks_cfg.get("audit_drug_keywords", []))
    per_keyword_matches: dict[str, list[str]] = {}
    for kw in audit_keywords:
        kw_l = kw.lower()
        per_keyword_matches[kw] = sorted(t for t in all_tnames if kw_l in t.lower())

    all_drug_and_pump_tracks = _match_keywords_ci(all_tnames, audit_keywords)

    vasopressor_keywords = list(tracks_cfg.get("vasopressor_keywords", []))
    if tracks_cfg.get("explicit_all_vaso_tracks"):
        vasopressor_tracks = [
            t for t in tracks_cfg["explicit_all_vaso_tracks"] if t in all_tnames_set
        ]
    else:
        vasopressor_tracks = _match_keywords_ci(all_tnames, vasopressor_keywords)

    pilot_vaso_keywords = list(tracks_cfg.get("pilot_vasopressor_keywords", ["NEPI", "PHEN"]))
    if tracks_cfg.get("explicit_pilot_vaso_tracks"):
        pilot_vasopressor_tracks = [
            t for t in tracks_cfg["explicit_pilot_vaso_tracks"] if t in all_tnames_set
        ]
    else:
        pilot_vasopressor_tracks = _match_keywords_ci(all_tnames, pilot_vaso_keywords)

    anaesthetic_keywords = list(tracks_cfg.get("anaesthetic_keywords", ["PPF", "RFTN"]))
    anaesthetic_tracks = _match_keywords_ci(all_tnames, anaesthetic_keywords)

    pump_prefix_keywords = list(tracks_cfg.get("pump_prefix_keywords", ["Orchestra/", "Fresenius/"]))
    pump_tracks = _match_keywords_ci(all_tnames, pump_prefix_keywords)

    return {
        "total_unique_tracks": len(all_tnames),
        "core_tracks": core_map,
        "core_tracks_present": core_presence,
        "nibp_tracks": nibp_tracks,
        "all_drug_and_pump_tracks": all_drug_and_pump_tracks,
        "vasopressor_tracks": vasopressor_tracks,
        "pilot_vasopressor_tracks": pilot_vasopressor_tracks,
        "anaesthetic_tracks": anaesthetic_tracks,
        "pump_tracks": pump_tracks,
        "per_keyword_matches": per_keyword_matches,
    }


def select_rate_evaluation_tracks(
    track_names: Sequence[str],
    preferred_keywords: Sequence[str] = ("RATE",),
    excluded_keywords: Sequence[str] = ("_VOL", "_CONC"),
) -> list[str]:
    """Strictly select discovered drug infusion rate tracks.

    Only returns tracks matching at least one keyword in preferred_keywords (e.g., 'RATE')
    case-insensitively while explicitly excluding any track containing excluded_keywords
    ('_VOL', '_CONC'). Never falls back to non-rate tracks; returns [] if none match.
    """
    if not track_names:
        return []
    pref_lower = [k.lower() for k in preferred_keywords]
    excl_lower = [k.lower() for k in excluded_keywords]
    matched = [
        t
        for t in track_names
        if any(k in t.lower() for k in pref_lower)
        and not any(ex in t.lower() for ex in excl_lower)
    ]
    return sorted(set(matched))


def detect_vasopressor_bolus_columns(
    cases_df: pd.DataFrame,
    bolus_tokens: Sequence[str] = ("phe", "eph", "epi", "nepi", "norepi", "vaso", "dopa", "dobu"),
) -> list[str]:
    """Dynamically detect intraoperative vasopressor bolus columns present in cases_df.

    Matches columns starting with 'intraop_' whose drug suffix starts with any vasopressor
    bolus token (e.g., intraop_phe, intraop_eph, intraop_epi). Never assumes columns exist.
    """
    detected: list[str] = []
    tokens_lower = tuple(t.lower() for t in bolus_tokens)
    for col in cases_df.columns:
        col_str = str(col)
        col_lower = col_str.lower()
        if not col_lower.startswith("intraop_"):
            continue
        suffix = col_lower[len("intraop_") :]
        parts = [p for p in suffix.split("_") if p]
        if any(suffix.startswith(tok) or any(p == tok for p in parts) for tok in tokens_lower):
            detected.append(col_str)
    return sorted(set(detected))


def ffill_short_gaps(arr: np.ndarray, max_gap_sec: int = 10) -> np.ndarray:
    """Forward-fill finite values across NaN gaps of length <= max_gap_sec.

    Longer NaN gaps (> max_gap_sec) and leading NaNs are left untouched as NaN.
    """
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.ndim != 1:
        raise ValueError(f"Expected 1D array for ffill_short_gaps, got shape {out.shape}")
    if out.size == 0 or max_gap_sec <= 0:
        return out

    finite = np.isfinite(out)
    if not np.any(finite) or np.all(finite):
        return out

    nan_mask = ~finite
    padded = np.empty(nan_mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = nan_mask.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)

    for s, e in zip(starts, ends):
        if s > 0 and (e - s) <= max_gap_sec:
            out[s:e] = out[s - 1]
    return out


def has_min_valid_waveform_duration(
    ecg: np.ndarray,
    pleth: np.ndarray,
    art: np.ndarray,
    fs: int = 125,
    min_valid_sec: float = 60.0,
) -> tuple[bool, float]:
    """Check whether all three core waveforms have >= min_valid_sec of simultaneously finite samples."""
    n = min(len(ecg), len(pleth), len(art))
    if n == 0 or fs <= 0:
        return False, 0.0
    valid_both = np.isfinite(ecg[:n]) & np.isfinite(pleth[:n]) & np.isfinite(art[:n])
    valid_sec = float(np.sum(valid_both)) / float(fs)
    return valid_sec >= float(min_valid_sec), valid_sec


# ---------------------------------------------------------------------------
# Anti-Aliased, NaN-Safe Resampling (500 Hz -> 125 Hz)
# ---------------------------------------------------------------------------


def find_contiguous_finite_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open [start, end) index pairs for contiguous finite runs in 1D array x."""
    x_arr = np.asarray(x)
    if x_arr.ndim != 1:
        raise ValueError(f"Expected 1D array, got shape {x_arr.shape}")
    if x_arr.size == 0:
        return []

    finite = np.isfinite(x_arr)
    if not np.any(finite):
        return []
    if np.all(finite):
        return [(0, int(x_arr.size))]

    padded = np.empty(finite.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = finite.view(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def downsample_waveform_nan_safe(
    x: np.ndarray,
    fs_in: int = 500,
    fs_out: int = 125,
    method: str = "butter_sosfiltfilt",
    butter_order: int = 8,
    butter_cutoff_hz: float = 50.0,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Anti-aliased downsampling of a 1D waveform with strict NaN-gap isolation.

    Each contiguous finite segment is low-pass filtered / resampled independently so:
      1. High-frequency energy above fs_out / 2 is strongly attenuated (no aliasing).
      2. NaN gaps never bleed NaNs into neighboring valid segments.
      3. Step discontinuities across NaN gaps never introduce filter ringing.
      4. Output sample index k always aligns to exact input index k * (fs_in // fs_out),
         preserving zero phase shift and exact timestamp alignment t = k / fs_out.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"Expected 1D waveform array, got shape {x_arr.shape}")
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError("Sampling frequencies must be positive.")
    if fs_in % fs_out != 0:
        raise ValueError(f"fs_in ({fs_in}) must be an integer multiple of fs_out ({fs_out}).")

    q = fs_in // fs_out
    if x_arr.size == 0:
        return np.empty(0, dtype=dtype)

    n_out = (x_arr.size + q - 1) // q
    if q == 1:
        return x_arr.astype(dtype, copy=True)

    y = np.full(n_out, np.nan, dtype=np.float64)
    runs = find_contiguous_finite_runs(x_arr)
    if not runs:
        return y.astype(dtype)

    if method == "butter_sosfiltfilt":
        nyquist_out = fs_out / 2.0
        if not (0.0 < butter_cutoff_hz < nyquist_out):
            raise ValueError(
                f"butter_cutoff_hz ({butter_cutoff_hz}) must lie strictly in (0, {nyquist_out})."
            )
        sos = signal.butter(
            butter_order,
            butter_cutoff_hz,
            btype="low",
            fs=fs_in,
            output="sos",
        )
        n_zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
        default_padlen = 3 * (2 * len(sos) + 1 - n_zeros)

        for start, end in runs:
            k_start = (start + q - 1) // q
            k_end = (end - 1) // q + 1
            if k_start >= k_end:
                continue

            seg = x_arr[start:end]
            offset = k_start * q - start
            if seg.size > default_padlen:
                seg_filt = signal.sosfiltfilt(sos, seg, padtype="odd")
            elif seg.size >= 2:
                seg_filt = signal.sosfiltfilt(sos, seg, padtype="odd", padlen=seg.size - 1)
            else:
                seg_filt = seg

            y[k_start:k_end] = seg_filt[offset::q][: k_end - k_start]

    elif method == "resample_poly":
        for start, end in runs:
            k_start = (start + q - 1) // q
            k_end = (end - 1) // q + 1
            if k_start >= k_end:
                continue

            offset = k_start * q - start
            seg_aligned = x_arr[start + offset : end]
            if seg_aligned.size <= 1:
                y[k_start:k_end] = seg_aligned[: k_end - k_start]
            else:
                resampled = signal.resample_poly(seg_aligned, up=1, down=q, padtype="line")
                y[k_start:k_end] = resampled[: k_end - k_start]
    else:
        raise ValueError(
            f"Unsupported antialias method '{method}'. Use 'butter_sosfiltfilt' or 'resample_poly'."
        )

    return y.astype(dtype)


# ---------------------------------------------------------------------------
# Exact Timeline Alignment (125 Hz Waveforms <-> 1 Hz Drugs / NIBP)
# ---------------------------------------------------------------------------


def build_time_axes(
    duration_sec: int,
    fs_out: int = 125,
    lowrate_fs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact aligned (t_waveform, t_lowrate) timestamp vectors starting at t=0."""
    t_wf = np.arange(duration_sec * fs_out, dtype=np.float64) / float(fs_out)
    t_lr = np.arange(duration_sec * lowrate_fs, dtype=np.float64) / float(lowrate_fs)
    return t_wf, t_lr


def align_lowrate_to_waveform_grid(
    lowrate_tracks: Mapping[str, np.ndarray],
    lowrate_timestamps: np.ndarray | Mapping[str, np.ndarray] | None,
    t0: float,
    duration_sec: int,
    lowrate_fs: int = 1,
) -> dict[str, np.ndarray]:
    """Map low-rate observations onto the exact grid anchored at core waveform t0..t0+duration_sec.

    Never truncates core waveforms to shorter low-rate tracks. When timestamps are provided,
    each finite observation is placed at round((ts - t0) * lowrate_fs) within [0, n_lr - 1],
    leaving unrecorded seconds as NaN.
    """
    n_lr = int(duration_sec) * int(lowrate_fs)
    aligned: dict[str, np.ndarray] = {}

    for key, raw_arr in lowrate_tracks.items():
        vals = np.asarray(raw_arr, dtype=np.float64).reshape(-1)
        grid = np.full(n_lr, np.nan, dtype=np.float32)

        if lowrate_timestamps is not None:
            if isinstance(lowrate_timestamps, Mapping):
                ts_raw = lowrate_timestamps.get(key)
            else:
                ts_raw = lowrate_timestamps

            if ts_raw is not None:
                ts = np.asarray(ts_raw, dtype=np.float64).reshape(-1)
                n_obs = min(vals.size, ts.size)
                if n_obs > 0:
                    v = vals[:n_obs]
                    t = ts[:n_obs]
                    valid = np.isfinite(v) & np.isfinite(t)
                    if np.any(valid):
                        idx = np.rint((t[valid] - float(t0)) * float(lowrate_fs)).astype(np.int64)
                        in_bounds = (idx >= 0) & (idx < n_lr)
                        if np.any(in_bounds):
                            grid[idx[in_bounds]] = v[valid][in_bounds].astype(np.float32)
                aligned[key] = grid
                continue

        # Fallback when timestamps are unavailable: place from index 0 and leave trailing seconds NaN
        n_copy = min(vals.size, n_lr)
        if n_copy > 0:
            grid[:n_copy] = vals[:n_copy].astype(np.float32)
        aligned[key] = grid

    return aligned


def align_waveform_and_lowrate(
    waveforms_highrate: Mapping[str, np.ndarray],
    lowrate_tracks: Mapping[str, np.ndarray],
    fs_in: int = 500,
    fs_out: int = 125,
    lowrate_fs: int = 1,
    downsample_kwargs: Mapping[str, Any] | None = None,
    wf_t0: float = 0.0,
    lowrate_timestamps: np.ndarray | Mapping[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Synchronize high-rate waveforms (downsampled to fs_out) and low-rate tracks on waveform t0.

    Duration is anchored strictly to the core high-rate waveforms (duration_sec = min_wf_len // fs_in)
    and is NEVER truncated to a shorter drug/NIBP track. Low-rate tracks are mapped onto the exact
    1 Hz timeline [0, duration_sec - 1] (using timestamps when provided), leaving unrecorded seconds
    as NaN.
    """
    if not waveforms_highrate:
        raise ValueError("waveforms_highrate cannot be empty.")

    duration_sec = min(int(len(arr)) // fs_in for arr in waveforms_highrate.values())
    if duration_sec <= 0:
        raise ValueError(
            f"Core waveform duration must be > 0 seconds (got {duration_sec}s)."
        )

    ds_opts = dict(downsample_kwargs or {})
    n_in = duration_sec * fs_in
    n_out = duration_sec * fs_out

    aligned_wf: dict[str, np.ndarray] = {}
    for key, arr in waveforms_highrate.items():
        cropped = np.asarray(arr[:n_in], dtype=np.float64)
        ds = downsample_waveform_nan_safe(
            cropped,
            fs_in=fs_in,
            fs_out=fs_out,
            **ds_opts,
        )
        if ds.size != n_out:
            raise RuntimeError(
                f"Downsampled length mismatch for '{key}': expected {n_out}, got {ds.size}."
            )
        aligned_wf[key] = ds.astype(np.float32, copy=False)

    aligned_lr = align_lowrate_to_waveform_grid(
        lowrate_tracks=lowrate_tracks,
        lowrate_timestamps=lowrate_timestamps,
        t0=wf_t0,
        duration_sec=duration_sec,
        lowrate_fs=lowrate_fs,
    )

    return aligned_wf, aligned_lr, duration_sec


# ---------------------------------------------------------------------------
# Active Infusion Verification & Deterministic Pilot Cohort Selection
# ---------------------------------------------------------------------------


def check_active_infusion(
    drug_arrays_1hz: Mapping[str, np.ndarray],
    min_active_seconds: int = 300,
    threshold: float = 0.0,
    preferred_keywords: Sequence[str] = ("RATE",),
    max_gap_sec: int = 10,
) -> tuple[bool, dict[str, Any]]:
    """Verify whether any NEPI/PHEN RATE track is active (> threshold) for >= min_active_seconds.

    Uses ffill_short_gaps(arr, max_gap_sec=max_gap_sec) so sparse ~0.5 Hz pump sampling
    (alternating NaNs on a 1 Hz grid) is not undercounted by 50%, while leaving gaps
    longer than max_gap_sec as NaN.
    """
    eval_tracks = select_rate_evaluation_tracks(
        list(drug_arrays_1hz.keys()),
        preferred_keywords=preferred_keywords,
    )
    if not eval_tracks:
        return False, {"evaluated_tracks": [], "max_track_active_seconds": 0, "per_track": {}}

    per_track: dict[str, dict[str, Any]] = {}
    max_active_sec = 0
    union_mask: np.ndarray | None = None

    for tname in eval_tracks:
        raw_arr = np.asarray(drug_arrays_1hz[tname], dtype=np.float64)
        filled_arr = ffill_short_gaps(raw_arr, max_gap_sec=max_gap_sec)
        active_mask = np.isfinite(filled_arr) & (filled_arr > threshold)
        active_sec = int(np.sum(active_mask))
        max_active_sec = max(max_active_sec, active_sec)

        if union_mask is None:
            union_mask = active_mask.copy()
        else:
            common = min(union_mask.size, active_mask.size)
            union_mask[:common] |= active_mask[:common]

        raw_nonzero = raw_arr[np.isfinite(raw_arr) & (raw_arr > threshold)]
        per_track[tname] = {
            "active_seconds": active_sec,
            "raw_nonzero_samples": int(raw_nonzero.size),
            "min_nonzero": float(np.min(raw_nonzero)) if raw_nonzero.size > 0 else None,
            "median_nonzero": float(np.median(raw_nonzero)) if raw_nonzero.size > 0 else None,
            "max_nonzero": float(np.max(raw_nonzero)) if raw_nonzero.size > 0 else None,
        }

    union_active_sec = int(np.sum(union_mask)) if union_mask is not None else 0
    is_active = max_active_sec >= min_active_seconds

    return is_active, {
        "evaluated_tracks": eval_tracks,
        "max_track_active_seconds": max_active_sec,
        "union_active_seconds": union_active_sec,
        "per_track": per_track,
    }


def get_core_waveform_caseids(
    trks_df: pd.DataFrame,
    core_tracks: Sequence[str],
) -> set[int]:
    """Return the set of caseids that contain ALL required core waveform tracks."""
    core_set = set(core_tracks)
    sub = trks_df[trks_df["tname"].isin(core_set)][["caseid", "tname"]].drop_duplicates()
    counts = sub.groupby("caseid")["tname"].nunique()
    return set(int(cid) for cid in counts[counts == len(core_set)].index.tolist())


def _normalize_subjectid(val: Any) -> int | str:
    """Normalize subjectid so integer-valued floats (e.g., 1234.0) become int(1234)."""
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if math.isfinite(float(val)) and float(val).is_integer():
            return int(val)
        return _safe_str(val)
    s = _safe_str(val).strip()
    if s.isdigit():
        return int(s)
    try:
        f = float(s)
        if math.isfinite(f) and f.is_integer():
            return int(f)
    except ValueError:
        pass
    return s


def extract_bolus_metadata(
    row: Mapping[str, Any],
    bolus_columns: Sequence[str],
) -> dict[str, float | None]:
    """Extract numeric intraoperative vasopressor bolus values from a cases.csv row."""
    out: dict[str, float | None] = {}
    for col in bolus_columns:
        val = _safe_float(row.get(col))
        out[col] = None if math.isnan(val) else float(val)
    return out


def select_pilot_cohort(
    cases_df: pd.DataFrame,
    trks_df: pd.DataFrame,
    core_tracks: Sequence[str],
    pilot_vaso_tracks: Sequence[str],
    all_vaso_tracks: Sequence[str],
    n_vaso: int = 10,
    n_control: int = 10,
    seed: int = 42,
    verify_vaso_fn: Callable[[int, list[str]], tuple[bool, dict[str, Any]]] | None = None,
    verify_control_fn: Callable[[int], tuple[bool, dict[str, Any]]] | None = None,
    bolus_columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically select n_vaso + n_control cases with strictly unique subjectids.

    - Vasopressor cases must have all core waveforms, >= 1 track in pilot_vaso_tracks,
      and pass verify_vaso_fn (if provided, e.g., active infusion > 0 for >= 5 min).
    - Control cases must have all core waveforms, ZERO tracks in all_vaso_tracks, and
      ZERO positive values (> 0) in any detected intraoperative vasopressor bolus column.
    - All selected cases across both groups have strictly distinct subjectids.
    """
    core_caseids = get_core_waveform_caseids(trks_df, core_tracks)

    # Map caseid -> set of tracks
    core_trks = trks_df[trks_df["caseid"].isin(core_caseids)][["caseid", "tname"]].drop_duplicates()
    case_to_tracks: dict[int, set[str]] = (
        core_trks.groupby("caseid")["tname"].apply(set).to_dict()
    )

    detected_bolus_cols = (
        list(bolus_columns)
        if bolus_columns is not None
        else detect_vasopressor_bolus_columns(cases_df)
    )

    # Filter cases_df to core_caseids with non-null subjectid, deterministically sorted by caseid
    eligible_cases = cases_df[cases_df["caseid"].isin(core_caseids)].copy()
    eligible_cases = eligible_cases.dropna(subset=["subjectid"]).drop_duplicates(subset=["caseid"])
    eligible_cases = eligible_cases.sort_values("caseid", kind="mergesort").reset_index(drop=True)

    pilot_vaso_set = set(pilot_vaso_tracks)
    all_vaso_set = set(all_vaso_tracks)

    vaso_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []

    for row in eligible_cases.to_dict(orient="records"):
        cid = int(row["caseid"])
        sid = _normalize_subjectid(row["subjectid"])
        tset = case_to_tracks.get(cid, set())
        matched_pilot_vaso = sorted(tset & pilot_vaso_set)
        matched_any_vaso = sorted(tset & all_vaso_set)
        bolus_vals = extract_bolus_metadata(row, detected_bolus_cols)
        has_vaso_bolus = any((v is not None and v > 0.0) for v in bolus_vals.values())

        if matched_pilot_vaso:
            vaso_rows.append(
                {
                    "caseid": cid,
                    "subjectid": sid,
                    "matched_pilot_vaso_tracks": matched_pilot_vaso,
                    "intraop_vasopressor_boluses": bolus_vals,
                    "row": row,
                }
            )
        elif not matched_any_vaso and not has_vaso_bolus:
            control_rows.append(
                {
                    "caseid": cid,
                    "subjectid": sid,
                    "matched_pilot_vaso_tracks": [],
                    "intraop_vasopressor_boluses": bolus_vals,
                    "row": row,
                }
            )

    rng = np.random.default_rng(seed)
    vaso_order = rng.permutation(len(vaso_rows))
    control_order = rng.permutation(len(control_rows))

    used_subjectids: set[Any] = set()
    selected_vaso: list[dict[str, Any]] = []
    selected_control: list[dict[str, Any]] = []

    for idx in vaso_order:
        if len(selected_vaso) >= n_vaso:
            break
        cand = vaso_rows[int(idx)]
        sid = cand["subjectid"]
        if sid in used_subjectids:
            continue

        verification_info: dict[str, Any] = {}
        if verify_vaso_fn is not None:
            ok, verification_info = verify_vaso_fn(
                cand["caseid"], cand["matched_pilot_vaso_tracks"]
            )
            if not ok:
                continue

        used_subjectids.add(sid)
        selected_vaso.append(
            {
                "caseid": cand["caseid"],
                "subjectid": sid,
                "cohort_group": "vasopressor",
                "matched_pilot_vaso_tracks": cand["matched_pilot_vaso_tracks"],
                "intraop_vasopressor_boluses": cand["intraop_vasopressor_boluses"],
                "verification": verification_info,
                "case_metadata": cand["row"],
            }
        )

    if len(selected_vaso) < n_vaso:
        raise RuntimeError(
            f"Requested {n_vaso} active vasopressor cases with unique subjectids, "
            f"but only found {len(selected_vaso)}."
        )

    for idx in control_order:
        if len(selected_control) >= n_control:
            break
        cand = control_rows[int(idx)]
        sid = cand["subjectid"]
        if sid in used_subjectids:
            continue

        verification_info = {}
        if verify_control_fn is not None:
            ok, verification_info = verify_control_fn(cand["caseid"])
            if not ok:
                continue

        used_subjectids.add(sid)
        selected_control.append(
            {
                "caseid": cand["caseid"],
                "subjectid": sid,
                "cohort_group": "control",
                "matched_pilot_vaso_tracks": [],
                "intraop_vasopressor_boluses": cand["intraop_vasopressor_boluses"],
                "verification": verification_info,
                "case_metadata": cand["row"],
            }
        )

    if len(selected_control) < n_control:
        raise RuntimeError(
            f"Requested {n_control} control cases with unique subjectids, "
            f"but only found {len(selected_control)}."
        )

    selected = selected_vaso + selected_control
    all_sids = [item["subjectid"] for item in selected]
    if len(set(all_sids)) != len(all_sids):
        raise AssertionError("Duplicate subjectid detected in selected pilot cohort!")

    return selected


# ---------------------------------------------------------------------------
# Synchronized VitalDB Case Loader (Timestamp-Anchored to Core Waveforms)
# ---------------------------------------------------------------------------


def unpack_vitaldb_to_numpy(
    raw: Any,
    n_tracks: int,
    with_timestamp: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Safely unpack VitalFile.to_numpy outputs across vitaldb versions & 1-track squeeze.

    Handles both:
      - tuple (vals, ts) returned when return_timestamp=True
      - 2D ndarray with timestamps in column 0 and track values in columns 1..n_tracks
      - 1D squeezed arrays when n_tracks == 1
    """
    if with_timestamp:
        if isinstance(raw, tuple) and len(raw) == 2:
            vals_raw, ts_raw = raw
            ts = np.asarray(ts_raw, dtype=np.float64).reshape(-1)
            vals = np.asarray(vals_raw, dtype=np.float64)
            if vals.size == 0:
                vals = np.empty((0, n_tracks), dtype=np.float64)
            elif vals.ndim == 1:
                vals = vals[:, None]
            return vals, ts

        arr = np.asarray(raw, dtype=np.float64)
        if arr.size == 0:
            return np.empty((0, n_tracks), dtype=np.float64), np.empty(0, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == n_tracks + 1:
            return arr[:, 1:], arr[:, 0]
        if arr.ndim == 1 and n_tracks == 0:
            return np.empty((arr.size, 0), dtype=np.float64), arr
        raise ValueError(
            f"Unexpected return_timestamp=True shape {arr.shape} for n_tracks={n_tracks}."
        )

    arr = np.asarray(raw, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, n_tracks), dtype=np.float64), None
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr, None


def load_vitaldb_case_synchronized(
    caseid: int,
    core_tracks: Mapping[str, str],
    drug_tracks: Sequence[str],
    nibp_tracks: Sequence[str],
    fs_in: int = 500,
    lowrate_fs: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load 500 Hz core waveforms and timestamp-anchored 1 Hz drug/NIBP tracks from one VitalFile.

    Core waveforms define t0 = wf_ts[0] and duration_sec = len(wf_ts) // fs_in. Core waveforms
    are never truncated to a shorter drug/NIBP track. Each finite low-rate observation is mapped
    to round((ts - t0) * lowrate_fs) within [0, duration_sec * lowrate_fs - 1], leaving
    unrecorded seconds as NaN.
    """
    import vitaldb  # Imported lazily so offline tests don't require network/vitaldb

    core_list = [core_tracks["ecg"], core_tracks["pleth"], core_tracks["art"]]
    drug_list = sorted(set(drug_tracks))
    nibp_list = sorted(set(nibp_tracks))
    lowrate_list = drug_list + [t for t in nibp_list if t not in drug_list]
    all_tracks = core_list + [t for t in lowrate_list if t not in core_list]

    vf = vitaldb.VitalFile(int(caseid), all_tracks)

    sig_params = inspect.signature(vf.to_numpy).parameters
    supports_ts = "return_timestamp" in sig_params

    if supports_ts:
        wf_raw = vf.to_numpy(core_list, interval=1.0 / fs_in, return_timestamp=True)
    else:
        wf_raw = vf.to_numpy(core_list, interval=1.0 / fs_in)
    wf_vals, wf_ts = unpack_vitaldb_to_numpy(wf_raw, n_tracks=len(core_list), with_timestamp=supports_ts)

    if wf_vals.shape[0] < fs_in:
        raise RuntimeError(f"Case {caseid}: core waveforms shorter than 1 second ({wf_vals.shape[0]} samples).")

    duration_sec = int(wf_vals.shape[0] // fs_in)
    t0 = float(wf_ts[0]) if (wf_ts is not None and wf_ts.size > 0) else 0.0

    waveforms_500hz = {
        "ecg": np.asarray(wf_vals[:, 0], dtype=np.float64),
        "pleth": np.asarray(wf_vals[:, 1], dtype=np.float64),
        "art": np.asarray(wf_vals[:, 2], dtype=np.float64),
    }

    if lowrate_list:
        if supports_ts:
            lr_raw = vf.to_numpy(lowrate_list, interval=1.0 / lowrate_fs, return_timestamp=True)
        else:
            lr_raw = vf.to_numpy(lowrate_list, interval=1.0 / lowrate_fs)
        lr_vals, lr_ts = unpack_vitaldb_to_numpy(
            lr_raw, n_tracks=len(lowrate_list), with_timestamp=supports_ts
        )
        raw_lr_dict = {tname: lr_vals[:, i] for i, tname in enumerate(lowrate_list)}
        aligned_lr = align_lowrate_to_waveform_grid(
            lowrate_tracks=raw_lr_dict,
            lowrate_timestamps=lr_ts,
            t0=t0,
            duration_sec=duration_sec,
            lowrate_fs=lowrate_fs,
        )
    else:
        aligned_lr = {}

    drugs_1hz = {tname: aligned_lr[tname] for tname in drug_list}
    nibp_1hz = {tname: aligned_lr[tname] for tname in nibp_list}

    return waveforms_500hz, drugs_1hz, nibp_1hz


# ---------------------------------------------------------------------------
# ART MAP Computation, Shard I/O, and Per-Case Reporting
# ---------------------------------------------------------------------------


def compute_1hz_art_map(art_125hz: np.ndarray, fs_out: int = 125) -> np.ndarray:
    """Compute 1 Hz Mean Arterial Pressure (mean of each 1-second ART block) safely."""
    arr = np.asarray(art_125hz, dtype=np.float64)
    n_sec = arr.size // fs_out
    if n_sec == 0:
        return np.empty(0, dtype=np.float32)

    blocks = arr[: n_sec * fs_out].reshape(n_sec, fs_out)
    finite_mask = np.isfinite(blocks)
    counts = finite_mask.sum(axis=1)
    sums = np.where(finite_mask, blocks, 0.0).sum(axis=1)

    art_map = np.full(n_sec, np.nan, dtype=np.float64)
    valid = counts > 0
    art_map[valid] = sums[valid] / counts[valid]
    return art_map.astype(np.float32)


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        f = float(val)
        return f
    except (TypeError, ValueError):
        return float("nan")


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val)


def save_pilot_shard(
    output_path: str | Path,
    ecg: np.ndarray,
    pleth: np.ndarray,
    art: np.ndarray,
    drugs_1hz: Mapping[str, np.ndarray],
    nibp_1hz: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    fs_waveform: int = 125,
    fs_lowrate: int = 1,
) -> Path:
    """Save a compressed .npz pilot shard without requiring pickle on load."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ecg_f32 = np.asarray(ecg, dtype=np.float32)
    pleth_f32 = np.asarray(pleth, dtype=np.float32)
    art_f32 = np.asarray(art, dtype=np.float32)

    if not (ecg_f32.size == pleth_f32.size == art_f32.size):
        raise ValueError("Core waveforms ecg, pleth, and art must have identical lengths.")
    if ecg_f32.size % fs_waveform != 0:
        raise ValueError(
            f"Waveform length ({ecg_f32.size}) must be a multiple of fs_waveform ({fs_waveform})."
        )
    duration_sec = ecg_f32.size // fs_waveform
    expected_lr_len = duration_sec * fs_lowrate

    drug_names = sorted(drugs_1hz.keys())
    if drug_names:
        drugs_mat = np.column_stack(
            [np.asarray(drugs_1hz[k], dtype=np.float32) for k in drug_names]
        )
        if drugs_mat.shape[0] != expected_lr_len:
            raise ValueError(
                f"Drug array length ({drugs_mat.shape[0]}) != expected ({expected_lr_len})."
            )
    else:
        drugs_mat = np.empty((expected_lr_len, 0), dtype=np.float32)

    nibp_names = sorted(nibp_1hz.keys())
    if nibp_names:
        nibp_mat = np.column_stack(
            [np.asarray(nibp_1hz[k], dtype=np.float32) for k in nibp_names]
        )
        if nibp_mat.shape[0] != expected_lr_len:
            raise ValueError(
                f"NIBP array length ({nibp_mat.shape[0]}) != expected ({expected_lr_len})."
            )
    else:
        nibp_mat = np.empty((expected_lr_len, 0), dtype=np.float32)

    bolus_meta_raw = metadata.get("intraop_vasopressor_boluses")
    bolus_meta: dict[str, float | None] = {}
    if isinstance(bolus_meta_raw, Mapping):
        for col, val in sorted(bolus_meta_raw.items()):
            fval = _safe_float(val)
            bolus_meta[str(col)] = None if math.isnan(fval) else float(fval)

    norm_sid = _normalize_subjectid(metadata["subjectid"])
    clean_meta = {
        "caseid": int(metadata["caseid"]),
        "subjectid": norm_sid,
        "weight": None if math.isnan(_safe_float(metadata.get("weight"))) else _safe_float(metadata.get("weight")),
        "age": None if math.isnan(_safe_float(metadata.get("age"))) else _safe_float(metadata.get("age")),
        "sex": _safe_str(metadata.get("sex")),
        "department": _safe_str(metadata.get("department")),
        "optype": _safe_str(metadata.get("optype")),
        "cohort_group": _safe_str(metadata.get("cohort_group")),
        "intraop_vasopressor_boluses": bolus_meta,
        "fs_waveform": int(fs_waveform),
        "fs_lowrate": int(fs_lowrate),
        "duration_sec": int(duration_sec),
    }

    np.savez_compressed(
        path,
        ecg=ecg_f32,
        pleth=pleth_f32,
        art=art_f32,
        drugs=drugs_mat.astype(np.float32, copy=False),
        drug_track_names=np.asarray(drug_names, dtype=str),
        nibp=nibp_mat.astype(np.float32, copy=False),
        nibp_track_names=np.asarray(nibp_names, dtype=str),
        fs_waveform=np.int32(fs_waveform),
        fs_lowrate=np.int32(fs_lowrate),
        duration_sec=np.int32(duration_sec),
        caseid=np.int64(clean_meta["caseid"]),
        subjectid=np.asarray(clean_meta["subjectid"]),
        weight=np.float32(_safe_float(metadata.get("weight"))),
        age=np.float32(_safe_float(metadata.get("age"))),
        sex=np.asarray(clean_meta["sex"], dtype=str),
        department=np.asarray(clean_meta["department"], dtype=str),
        optype=np.asarray(clean_meta["optype"], dtype=str),
        cohort_group=np.asarray(clean_meta["cohort_group"], dtype=str),
        metadata_json=np.asarray(json.dumps(clean_meta), dtype=str),
    )
    return path


def load_pilot_shard(shard_path: str | Path) -> dict[str, Any]:
    """Load a compressed .npz pilot shard safely with allow_pickle=False."""
    with np.load(Path(shard_path), allow_pickle=False) as z:
        drug_names = [str(x) for x in z["drug_track_names"].tolist()]
        nibp_names = [str(x) for x in z["nibp_track_names"].tolist()]
        drugs_mat = z["drugs"]
        nibp_mat = z["nibp"]

        drugs_dict = {name: drugs_mat[:, i].copy() for i, name in enumerate(drug_names)}
        nibp_dict = {name: nibp_mat[:, i].copy() for i, name in enumerate(nibp_names)}
        metadata = json.loads(str(z["metadata_json"].item()))

        return {
            "ecg": z["ecg"].copy(),
            "pleth": z["pleth"].copy(),
            "art": z["art"].copy(),
            "drugs": drugs_dict,
            "drugs_matrix": drugs_mat.copy(),
            "drug_track_names": drug_names,
            "nibp": nibp_dict,
            "nibp_matrix": nibp_mat.copy(),
            "nibp_track_names": nibp_names,
            "fs_waveform": int(z["fs_waveform"].item()),
            "fs_lowrate": int(z["fs_lowrate"].item()),
            "duration_sec": int(z["duration_sec"].item()),
            "metadata": metadata,
        }


def _percentiles_dict(values: np.ndarray) -> dict[str, float | None]:
    if values.size == 0:
        return {"p05": None, "p25": None, "p50": None, "p75": None, "p95": None}
    q = np.percentile(values, [5, 25, 50, 75, 95])
    return {
        "p05": round(float(q[0]), 2),
        "p25": round(float(q[1]), 2),
        "p50": round(float(q[2]), 2),
        "p75": round(float(q[3]), 2),
        "p95": round(float(q[4]), 2),
    }


def summarize_pilot_case(
    ecg: np.ndarray,
    pleth: np.ndarray,
    art: np.ndarray,
    drugs_1hz: Mapping[str, np.ndarray],
    nibp_1hz: Mapping[str, np.ndarray],
    metadata: Mapping[str, Any],
    fs_waveform: int = 125,
    art_physio_min: float = 20.0,
    art_physio_max: float = 250.0,
) -> dict[str, Any]:
    """Compute per-case pilot cache report summary."""
    duration_sec = int(len(ecg) // fs_waveform)
    nan_pct = {
        "ecg": round(float(100.0 * np.mean(~np.isfinite(ecg))), 3) if len(ecg) else 100.0,
        "pleth": round(float(100.0 * np.mean(~np.isfinite(pleth))), 3) if len(pleth) else 100.0,
        "art": round(float(100.0 * np.mean(~np.isfinite(art))), 3) if len(art) else 100.0,
    }

    art_map_1hz = compute_1hz_art_map(art, fs_out=fs_waveform)
    finite_map = art_map_1hz[np.isfinite(art_map_1hz)]
    physio_map = finite_map[(finite_map >= art_physio_min) & (finite_map <= art_physio_max)]

    drug_summary: dict[str, dict[str, Any]] = {}
    for tname in sorted(drugs_1hz.keys()):
        arr = np.asarray(drugs_1hz[tname], dtype=np.float64)
        finite = np.isfinite(arr)
        pos = arr[finite & (arr > 0.0)]
        filled = ffill_short_gaps(arr, max_gap_sec=10)
        active_ffill = int(np.sum(np.isfinite(filled) & (filled > 0.0)))
        drug_summary[tname] = {
            "nan_pct": round(float(100.0 * np.mean(~finite)), 3) if arr.size else 100.0,
            "active_seconds_gt0": int(pos.size),
            "active_seconds_ffill10_gt0": active_ffill,
            "min_nonzero": round(float(np.min(pos)), 4) if pos.size else None,
            "median_nonzero": round(float(np.median(pos)), 4) if pos.size else None,
            "max_nonzero": round(float(np.max(pos)), 4) if pos.size else None,
        }

    nibp_summary: dict[str, dict[str, Any]] = {}
    for tname in sorted(nibp_1hz.keys()):
        arr = np.asarray(nibp_1hz[tname], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        nibp_summary[tname] = {
            "non_nan_readings": int(valid.size),
            "median": round(float(np.median(valid)), 2) if valid.size else None,
        }

    return {
        "caseid": int(metadata["caseid"]),
        "subjectid": _normalize_subjectid(metadata["subjectid"]),
        "cohort_group": metadata.get("cohort_group", ""),
        "weight": metadata.get("weight"),
        "age": metadata.get("age"),
        "sex": metadata.get("sex", ""),
        "department": metadata.get("department", ""),
        "optype": metadata.get("optype", ""),
        "intraop_vasopressor_boluses": dict(metadata.get("intraop_vasopressor_boluses") or {}),
        "duration_sec": duration_sec,
        "duration_min": round(duration_sec / 60.0, 2),
        "nan_pct": nan_pct,
        "art_map_percentiles_raw": _percentiles_dict(finite_map),
        "art_map_percentiles_physio": _percentiles_dict(physio_map),
        "art_map_finite_seconds": int(finite_map.size),
        "drugs": drug_summary,
        "nibp": nibp_summary,
    }


# ---------------------------------------------------------------------------
# Diagnostic Plotting (30s Clean Zoom + Full-Case ART MAP & Vasopressor Overlay)
# ---------------------------------------------------------------------------


def find_clean_window(
    ecg: np.ndarray,
    pleth: np.ndarray,
    art: np.ndarray,
    fs: int = 125,
    window_sec: int = 30,
    prefer_mask_1hz: np.ndarray | None = None,
) -> int:
    """Find the best start second for a clean window_sec zoom across ECG, PPG, and ART."""
    duration_sec = min(len(ecg), len(pleth), len(art)) // fs
    if duration_sec <= window_sec:
        return 0

    best_start = 0
    best_score = (-1, -1.0, -1)  # (no_nan_and_nonflat, preferred_frac, -nan_count)

    step = max(1, window_sec // 6)
    for s in range(0, duration_sec - window_sec + 1, step):
        i0 = s * fs
        i1 = (s + window_sec) * fs
        e_seg = ecg[i0:i1]
        p_seg = pleth[i0:i1]
        a_seg = art[i0:i1]

        nan_count = int(
            np.sum(~np.isfinite(e_seg))
            + np.sum(~np.isfinite(p_seg))
            + np.sum(~np.isfinite(a_seg))
        )
        if nan_count == 0:
            nonflat = (
                float(np.std(e_seg)) > 1e-6
                and float(np.std(p_seg)) > 1e-6
                and float(np.std(a_seg)) > 1e-3
            )
            art_pulsatile = float(np.mean(a_seg)) > 30.0 and float(np.ptp(a_seg)) > 15.0
            if art_pulsatile and window_sec >= 10:
                # Ensure pulsatility holds across the entire zoom window (reject half-damped transitions)
                block_len = 5 * fs
                n_blocks = len(a_seg) // block_len
                if n_blocks >= 2:
                    blocks = a_seg[: n_blocks * block_len].reshape(n_blocks, block_len)
                    art_pulsatile = bool(
                        np.all(np.mean(blocks, axis=1) > 30.0)
                        and np.all(np.ptp(blocks, axis=1) > 15.0)
                    )
            if nonflat and art_pulsatile:
                clean_flag = 3
            elif nonflat:
                clean_flag = 2
            else:
                clean_flag = 1
        else:
            clean_flag = 0

        pref_frac = 0.0
        if prefer_mask_1hz is not None and s + window_sec <= len(prefer_mask_1hz):
            pref_frac = float(np.mean(prefer_mask_1hz[s : s + window_sec]))

        score = (clean_flag, round(pref_frac, 3), -nan_count)
        if score > best_score:
            best_score = score
            best_start = s
            if clean_flag == 3 and (prefer_mask_1hz is None or pref_frac >= 0.99):
                break

    return best_start


def plot_pilot_case_diagnostics(
    shard: Mapping[str, Any],
    output_path: str | Path,
    vasopressor_track_names: Sequence[str] = (),
    zoom_window_sec: int = 30,
) -> Path:
    """Create a 4-panel diagnostic figure: 30s clean zoom (ECG, PPG, ART) + full-case MAP & vaso."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ecg = shard["ecg"]
    pleth = shard["pleth"]
    art = shard["art"]
    fs = int(shard["fs_waveform"])
    meta = shard["metadata"]
    drugs_dict: Mapping[str, np.ndarray] = shard["drugs"]
    duration_sec = int(shard["duration_sec"])

    # Identify active vasopressor rate tracks present in this case
    case_vaso_tracks = [t for t in sorted(drugs_dict.keys()) if t in set(vasopressor_track_names)]
    plot_vaso_tracks = select_rate_evaluation_tracks(case_vaso_tracks, preferred_keywords=("RATE",))

    prefer_mask = None
    if plot_vaso_tracks:
        prefer_mask = np.zeros(duration_sec, dtype=bool)
        for tname in plot_vaso_tracks:
            arr_filled = ffill_short_gaps(np.asarray(drugs_dict[tname], dtype=np.float64), max_gap_sec=10)
            prefer_mask |= np.isfinite(arr_filled) & (arr_filled > 0.0)
        if not np.any(prefer_mask):
            prefer_mask = None

    zoom_start_sec = find_clean_window(
        ecg, pleth, art, fs=fs, window_sec=zoom_window_sec, prefer_mask_1hz=prefer_mask
    )
    i0 = zoom_start_sec * fs
    i1 = min(len(ecg), (zoom_start_sec + zoom_window_sec) * fs)
    t_zoom = np.arange(i0, i1, dtype=np.float64) / float(fs)

    art_map_1hz = compute_1hz_art_map(art, fs_out=fs)
    t_min = np.arange(len(art_map_1hz), dtype=np.float64) / 60.0

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = GridSpec(4, 1, height_ratios=[1.0, 1.0, 1.0, 1.4], figure=fig)

    ax_ecg = fig.add_subplot(gs[0])
    ax_ppg = fig.add_subplot(gs[1], sharex=ax_ecg)
    ax_art = fig.add_subplot(gs[2], sharex=ax_ecg)
    ax_map = fig.add_subplot(gs[3])

    ax_ecg.plot(t_zoom, ecg[i0:i1], color="#1f77b4", linewidth=0.8)
    ax_ecg.set_ylabel("ECG_II (raw)")
    ax_ecg.set_title(
        f"30s Waveform Zoom (t = {zoom_start_sec}s to {zoom_start_sec + zoom_window_sec}s, 125 Hz)"
    )
    ax_ecg.grid(True, alpha=0.25)

    ax_ppg.plot(t_zoom, pleth[i0:i1], color="#2ca02c", linewidth=0.9)
    ax_ppg.set_ylabel("PLETH (raw)")
    ax_ppg.grid(True, alpha=0.25)

    ax_art.plot(t_zoom, art[i0:i1], color="#d62728", linewidth=0.9)
    ax_art.set_ylabel("ART (mmHg)")
    ax_art.set_xlabel("Time from case start (seconds)")
    ax_art.grid(True, alpha=0.25)

    # Full-case ART MAP + Vasopressor overlay
    ax_map.plot(t_min, art_map_1hz, color="#d62728", linewidth=0.9, alpha=0.85, label="ART MAP (1 Hz)")
    ax_map.axvspan(
        zoom_start_sec / 60.0,
        (zoom_start_sec + zoom_window_sec) / 60.0,
        color="#ffdd57",
        alpha=0.35,
        label="30s zoom window",
    )
    ax_map.set_ylabel("ART MAP (mmHg)", color="#d62728")
    ax_map.set_xlabel("Time from case start (minutes)")
    ax_map.tick_params(axis="y", labelcolor="#d62728")
    ax_map.grid(True, alpha=0.25)

    # Set clean y-limits for MAP based on physiological values if available
    finite_map = art_map_1hz[np.isfinite(art_map_1hz)]
    physio = finite_map[(finite_map >= 20.0) & (finite_map <= 250.0)]
    if physio.size > 0:
        y_lo = max(0.0, float(np.percentile(physio, 1)) - 15.0)
        y_hi = min(260.0, float(np.percentile(physio, 99)) + 15.0)
        ax_map.set_ylim(y_lo, max(y_lo + 20.0, y_hi))

    ax_drug = ax_map.twinx()
    drug_colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#17becf"]
    if plot_vaso_tracks:
        for idx, tname in enumerate(plot_vaso_tracks):
            arr_plot = ffill_short_gaps(
                np.asarray(drugs_dict[tname], dtype=np.float64), max_gap_sec=10
            )
            ax_drug.step(
                t_min[: len(arr_plot)],
                arr_plot,
                where="post",
                color=drug_colors[idx % len(drug_colors)],
                linewidth=1.3,
                label=f"{tname} (raw, ffill<=10s)",
            )
        ax_drug.set_ylabel("Vasopressor Rate (raw units)", color="#1f77b4")
        ax_drug.tick_params(axis="y", labelcolor="#1f77b4")
        h1, l1 = ax_map.get_legend_handles_labels()
        h2, l2 = ax_drug.get_legend_handles_labels()
        ax_map.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    else:
        ax_drug.set_yticks([])
        ax_drug.set_ylabel("No vasopressor tracks", color="#555555")
        ax_map.legend(loc="upper right", fontsize=8)

    weight_str = f"{meta['weight']:.1f} kg" if meta.get("weight") is not None else "NA"
    fig.suptitle(
        f"Case {meta['caseid']} | Subject {meta['subjectid']} | "
        f"Group: {meta.get('cohort_group', 'unknown')} | "
        f"Dept: {meta.get('department', 'NA')} | "
        f"Weight: {weight_str} | Duration: {duration_sec / 60.0:.1f} min",
        fontsize=12,
        fontweight="bold",
    )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
