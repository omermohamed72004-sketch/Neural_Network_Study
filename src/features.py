"""Phase 2 KVO-Filtered Drug Feature Extraction, PPG Perfusion Proxies, & Calibration Targets.

Key physiological & VitalDB conventions verified in Phase 1:
  - Orchestra `*_RATE` tracks are recorded in mL/hr; 0.1 mL/hr is a KVO standby rate.
  - Sparse ~0.5 Hz pump sampling is filled over <=10s gaps via `ffill_short_gaps`, then
    values < 1.0 mL/hr are zeroed (KVO filter).
  - Vasopressor rates are normalized by patient weight (mL/kg/hr); missing weight is
    flagged cleanly without crashing.
  - Calibration anchor `BP_0` (`map_0`, `sbp_0`, `dbp_0`, `ppg_amp_0`) is computed as the
    median of the first 3 SQI-passing windows in each case (skipping cases with < 20 clean
    windows). Nearest valid `Solar8000/NIBP_MBP` within +/- 15 min of `BP_0` is logged.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.vitaldb_utils import ffill_short_gaps

DEFAULT_VASO_AGENTS: tuple[str, ...] = ("NEPI", "PHEN", "DOPA", "EPI", "VASO", "DOBU")

TARGET_NAMES: tuple[str, ...] = (
    "delta_map",
    "delta_sbp",
    "delta_dbp",
    "map",
    "sbp",
    "dbp",
)


def build_feature_names(vaso_agents: Sequence[str] = DEFAULT_VASO_AGENTS) -> list[str]:
    """Return ordered list of scalar feature names corresponding to feature matrix columns."""
    names: list[str] = []
    for agent in vaso_agents:
        ag = agent.lower()
        names.extend([f"{ag}_rate_10s", f"{ag}_rate_5m", f"{ag}_rate_15m"])
    names.extend(
        [
            "vaso_active",
            "ppf20_ce_10s",
            "rftn_ce_10s",
            "ppg_amp",
            "ppg_amp_ratio",
            "time_since_cal_sec",
        ]
    )
    return names


def apply_kvo_filter(
    raw_rate_1hz: np.ndarray,
    max_gap_sec: int = 10,
    kvo_threshold_ml_hr: float = 1.0,
) -> np.ndarray:
    """Forward-fill <=max_gap_sec gaps, zero KVO standby rates (< kvo_threshold), and fill NaNs with 0."""
    filled = ffill_short_gaps(np.asarray(raw_rate_1hz, dtype=np.float64), max_gap_sec=max_gap_sec)
    active = np.where(np.isfinite(filled) & (filled >= float(kvo_threshold_ml_hr)), filled, 0.0)
    return active.astype(np.float64)


def _match_agent_rate_tracks(
    drug_track_names: Sequence[str],
    agent: str,
) -> list[str]:
    """Find RATE tracks for a specific vasopressor agent while excluding _VOL/_CONC and NEPI/EPI overlap."""
    ag = agent.upper()
    matched: list[str] = []
    for tname in drug_track_names:
        upper = tname.upper()
        if "RATE" not in upper or "_VOL" in upper or "_CONC" in upper:
            continue
        # Extract the track stem after '/' (e.g., 'Orchestra/NEPI_RATE' -> 'NEPI_RATE')
        stem = upper.split("/")[-1]
        tokens = stem.split("_")
        # Exact token match (e.g., 'EPI' does NOT match 'NEPI')
        if ag in tokens or stem.startswith(f"{ag}_") or stem.startswith(f"{ag}20_") or stem.startswith(f"{ag}50_"):
            matched.append(tname)
    return sorted(matched)


def _causal_window_mean(arr_1hz: np.ndarray, t_ends_sec: np.ndarray, lookback_sec: int) -> np.ndarray:
    """Compute causal rolling mean over [t_end - lookback_sec, t_end) assuming 0 before t=0."""
    n = arr_1hz.size
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(arr_1hz, out=csum[1:])

    ends = np.clip(t_ends_sec.astype(np.int64), 0, n)
    starts = np.maximum(0, ends - int(lookback_sec))
    return (csum[ends] - csum[starts]) / float(lookback_sec)


def _extract_anaesthetic_ce_1hz(
    drugs_1hz: Mapping[str, np.ndarray],
    duration_sec: int,
    candidate_tracks: Sequence[str],
    max_gap_sec: int = 10,
) -> np.ndarray:
    """Combine one or more anaesthetic *_CE tracks (e.g., RFTN20_CE / RFTN50_CE) onto 1 Hz array."""
    combined = np.zeros(duration_sec, dtype=np.float64)
    for tname in candidate_tracks:
        if tname not in drugs_1hz:
            continue
        arr = np.asarray(drugs_1hz[tname], dtype=np.float64)[:duration_sec]
        filled = ffill_short_gaps(arr, max_gap_sec=max_gap_sec)
        valid = np.isfinite(filled) & (filled > 0.0)
        combined[: filled.size] = np.where(valid, filled, combined[: filled.size])
    return combined


def extract_all_window_drug_context(
    drugs_1hz: Mapping[str, np.ndarray],
    duration_sec: int,
    window_starts_sec: np.ndarray,
    window_sec: int = 10,
    weight_kg: float | None = None,
    feature_config: Mapping[str, Any] | None = None,
    anaesthetic_ce_tracks: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Extract KVO-filtered vasopressor rates, rolling means, vaso_active, and anaesthetic CE for ALL windows.

    Running on all raw windows before SQI filtering enables the Phase 2 critical bias audit
    (comparing SQI pass rates on vaso_active=True vs vaso_active=False windows).
    """
    cfg = dict(feature_config or {})
    max_gap_sec = int(cfg.get("max_drug_ffill_gap_sec", 10))
    kvo_thresh = float(cfg.get("kvo_threshold_ml_hr", 1.0))
    lookback_active = int(cfg.get("vaso_active_lookback_sec", 60))
    roll_short = int(cfg.get("rolling_short_sec", 300))
    roll_long = int(cfg.get("rolling_long_sec", 900))
    vaso_agents = tuple(cfg.get("vasopressor_agents", DEFAULT_VASO_AGENTS))

    ce_cfg = anaesthetic_ce_tracks or {
        "ppf": ("Orchestra/PPF20_CE",),
        "rftn": ("Orchestra/RFTN20_CE", "Orchestra/RFTN50_CE"),
    }

    n_windows = int(len(window_starts_sec))
    t_starts = np.asarray(window_starts_sec, dtype=np.int64)
    t_ends = t_starts + int(window_sec)

    # Validate patient weight
    weight_valid = (
        weight_kg is not None
        and isinstance(weight_kg, (int, float, np.number))
        and math.isfinite(float(weight_kg))
        and float(weight_kg) > 0.0
    )
    weight_val = float(weight_kg) if weight_valid else float("nan")
    weight_missing = not weight_valid

    drug_names = list(drugs_1hz.keys())
    any_vaso_active_1hz = np.zeros(duration_sec, dtype=bool)
    agent_ml_hr_1hz: dict[str, np.ndarray] = {}
    agent_features: dict[str, np.ndarray] = {}

    for agent in vaso_agents:
        ag = agent.lower()
        matched_tracks = _match_agent_rate_tracks(drug_names, agent)
        rate_ml_hr = np.zeros(duration_sec, dtype=np.float64)
        for tname in matched_tracks:
            arr = np.asarray(drugs_1hz[tname], dtype=np.float64)[:duration_sec]
            kvo_clean = apply_kvo_filter(
                arr,
                max_gap_sec=max_gap_sec,
                kvo_threshold_ml_hr=kvo_thresh,
            )
            rate_ml_hr[: kvo_clean.size] += kvo_clean

        agent_ml_hr_1hz[agent] = rate_ml_hr
        any_vaso_active_1hz |= rate_ml_hr >= kvo_thresh

        if weight_valid:
            rate_norm = rate_ml_hr / weight_val
            agent_features[f"{ag}_rate_10s"] = _causal_window_mean(rate_norm, t_ends, window_sec).astype(np.float32)
            agent_features[f"{ag}_rate_5m"] = _causal_window_mean(rate_norm, t_ends, roll_short).astype(np.float32)
            agent_features[f"{ag}_rate_15m"] = _causal_window_mean(rate_norm, t_ends, roll_long).astype(np.float32)
        else:
            raw_10s = _causal_window_mean(rate_ml_hr, t_ends, window_sec)
            raw_5m = _causal_window_mean(rate_ml_hr, t_ends, roll_short)
            raw_15m = _causal_window_mean(rate_ml_hr, t_ends, roll_long)
            agent_features[f"{ag}_rate_10s"] = np.where(raw_10s == 0.0, 0.0, np.nan).astype(np.float32)
            agent_features[f"{ag}_rate_5m"] = np.where(raw_5m == 0.0, 0.0, np.nan).astype(np.float32)
            agent_features[f"{ag}_rate_15m"] = np.where(raw_15m == 0.0, 0.0, np.nan).astype(np.float32)

    # Binary vaso_active per window: any vasopressor >= 1.0 mL/hr in window OR preceding 60s
    active_csum = np.empty(duration_sec + 1, dtype=np.int64)
    active_csum[0] = 0
    np.cumsum(any_vaso_active_1hz.astype(np.int64), out=active_csum[1:])
    win_lookback_starts = np.maximum(0, t_starts - lookback_active)
    win_ends_clipped = np.clip(t_ends, 0, duration_sec)
    vaso_active_win = (active_csum[win_ends_clipped] - active_csum[win_lookback_starts]) > 0

    total_active_vaso_seconds = int(np.sum(any_vaso_active_1hz))

    # Anaesthetic context (10s mean)
    ppf_1hz = _extract_anaesthetic_ce_1hz(
        drugs_1hz, duration_sec, ce_cfg.get("ppf", ("Orchestra/PPF20_CE",)), max_gap_sec=max_gap_sec
    )
    rftn_1hz = _extract_anaesthetic_ce_1hz(
        drugs_1hz,
        duration_sec,
        ce_cfg.get("rftn", ("Orchestra/RFTN20_CE", "Orchestra/RFTN50_CE")),
        max_gap_sec=max_gap_sec,
    )
    ppf_10s = _causal_window_mean(ppf_1hz, t_ends, window_sec).astype(np.float32)
    rftn_10s = _causal_window_mean(rftn_1hz, t_ends, window_sec).astype(np.float32)

    return {
        "vaso_agents": vaso_agents,
        "agent_features": agent_features,
        "vaso_active": vaso_active_win,
        "total_active_vaso_seconds": total_active_vaso_seconds,
        "ppf20_ce_10s": ppf_10s,
        "rftn_ce_10s": rftn_10s,
        "weight_missing": weight_missing,
        "weight_kg": None if weight_missing else weight_val,
    }


def find_nearest_nibp_mbp(
    nibp_1hz: Mapping[str, np.ndarray],
    t_cal_sec: float,
    max_offset_sec: float = 900.0,
    nibp_map_track: str = "Solar8000/NIBP_MBP",
) -> tuple[float, float]:
    """Find the nearest valid NIBP_MBP reading within +/- max_offset_sec of t_cal_sec."""
    if nibp_map_track not in nibp_1hz:
        return float("nan"), float("nan")

    arr = np.asarray(nibp_1hz[nibp_map_track], dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(arr) & (arr >= 35.0) & (arr <= 180.0))
    if valid_idx.size == 0:
        return float("nan"), float("nan")

    offsets = valid_idx.astype(np.float64) - float(t_cal_sec)
    abs_offsets = np.abs(offsets)
    best_pos = int(np.argmin(abs_offsets))
    if abs_offsets[best_pos] > float(max_offset_sec):
        return float("nan"), float("nan")

    best_idx = int(valid_idx[best_pos])
    return float(arr[best_idx]), float(offsets[best_pos])


def extract_case_clean_dataset(
    shard: Mapping[str, Any],
    sqi_result: Mapping[str, Any],
    drug_context: Mapping[str, Any],
    feature_config: Mapping[str, Any] | None = None,
    nibp_map_track: str = "Solar8000/NIBP_MBP",
) -> dict[str, Any] | None:
    """Assemble strictly post-calibration [ECG, PPG] waveforms, feature matrix, BP_0, and targets.

    - Skips cases with active vasopressor infusion (`total_active_vaso_seconds > 0`) and
      missing patient weight so no NaN rates can enter training tensors.
    - Uses the first `calibration_n_windows` (default 3) SQI-passing windows solely as the
      `BP_0` calibration anchor (`t_cal_sec = end of 3rd calibration window`) and exports
      ONLY strictly post-calibration windows (`eval_idx = passed_idx[n_cal:]`), requiring
      `len(eval_idx) >= min_clean_windows_per_case` (default 20).
    - ART is strictly excluded from the input `waveforms` tensor `(N_eval, 2, 1250)`.
    """
    cfg = dict(feature_config or {})
    min_clean = int(cfg.get("min_clean_windows_per_case", 20))
    n_cal = int(cfg.get("calibration_n_windows", 3))
    nibp_max_offset = float(cfg.get("nibp_cal_max_offset_sec", 900.0))

    # Skip active-vasopressor cases that are missing patient weight (cannot normalize mL/kg/hr)
    if bool(drug_context.get("weight_missing")) and int(drug_context.get("total_active_vaso_seconds", 0)) > 0:
        return None

    passed_mask = np.asarray(sqi_result["passed"], dtype=bool)
    passed_idx = np.flatnonzero(passed_mask)
    if passed_idx.size < n_cal + min_clean:
        return None

    cal_idx = passed_idx[:n_cal]
    eval_idx = passed_idx[n_cal:]

    win_samples = int(sqi_result["window_samples"])
    window_sec = int(sqi_result["window_sec"])
    n_windows = int(sqi_result["n_windows"])
    total_used = n_windows * win_samples

    ecg_all = np.asarray(shard["ecg"][:total_used], dtype=np.float32).reshape(n_windows, win_samples)
    ppg_all = np.asarray(shard["pleth"][:total_used], dtype=np.float32).reshape(n_windows, win_samples)

    # Input waveforms strictly [ECG, PPG] -> shape (N_eval, 2, 1250); ART excluded from inputs!
    waveforms_clean = np.stack([ecg_all[eval_idx], ppg_all[eval_idx]], axis=1).astype(
        np.float32, copy=False
    )

    art_stats = sqi_result["window_art_stats"]
    win_starts = np.asarray(sqi_result["window_starts_sec"], dtype=np.int32)
    ppg_amp_all = np.asarray(sqi_result["window_ppg_amp"], dtype=np.float32)

    # Calibration anchor BP_0 = median of first 3 SQI-passing windows; t_cal_sec = end of calibration block
    map_0 = float(np.median(art_stats["map"][cal_idx]))
    sbp_0 = float(np.median(art_stats["sbp"][cal_idx]))
    dbp_0 = float(np.median(art_stats["dbp"][cal_idx]))
    ppg_amp_0 = float(np.median(ppg_amp_all[cal_idx]))
    t_cal_sec = float(win_starts[cal_idx[-1]] + window_sec)

    nibp_map_0, nibp_map_0_offset_sec = find_nearest_nibp_mbp(
        shard.get("nibp", {}),
        t_cal_sec=t_cal_sec,
        max_offset_sec=nibp_max_offset,
        nibp_map_track=nibp_map_track,
    )

    # Strictly post-calibration targets
    clean_map = art_stats["map"][eval_idx].astype(np.float32)
    clean_sbp = art_stats["sbp"][eval_idx].astype(np.float32)
    clean_dbp = art_stats["dbp"][eval_idx].astype(np.float32)
    delta_map = (clean_map - np.float32(map_0)).astype(np.float32)
    delta_sbp = (clean_sbp - np.float32(sbp_0)).astype(np.float32)
    delta_dbp = (clean_dbp - np.float32(dbp_0)).astype(np.float32)

    targets = np.column_stack([delta_map, delta_sbp, delta_dbp, clean_map, clean_sbp, clean_dbp]).astype(
        np.float32
    )

    clean_t_start = win_starts[eval_idx]
    time_since_cal_sec = (clean_t_start.astype(np.float64) - t_cal_sec).astype(np.float32)
    if not np.all(time_since_cal_sec >= 0.0):
        raise AssertionError(
            f"Non-causal post-calibration timestamp detected: min time_since_cal_sec={np.min(time_since_cal_sec)}"
        )

    clean_ppg_amp = ppg_amp_all[eval_idx].astype(np.float32)
    clean_ppg_amp_ratio = np.clip(
        clean_ppg_amp / np.float32(max(ppg_amp_0, 1e-6)),
        0.05,
        10.0,
    ).astype(np.float32)

    vaso_agents = drug_context["vaso_agents"]
    feature_names = build_feature_names(vaso_agents)
    agent_features = drug_context["agent_features"]
    clean_vaso_active = np.asarray(drug_context["vaso_active"][eval_idx], dtype=bool)
    clean_ppf = np.asarray(drug_context["ppf20_ce_10s"][eval_idx], dtype=np.float32)
    clean_rftn = np.asarray(drug_context["rftn_ce_10s"][eval_idx], dtype=np.float32)

    feat_cols: list[np.ndarray] = []
    for agent in vaso_agents:
        ag = agent.lower()
        feat_cols.append(agent_features[f"{ag}_rate_10s"][eval_idx])
        feat_cols.append(agent_features[f"{ag}_rate_5m"][eval_idx])
        feat_cols.append(agent_features[f"{ag}_rate_15m"][eval_idx])
    feat_cols.extend(
        [
            clean_vaso_active.astype(np.float32),
            clean_ppf,
            clean_rftn,
            clean_ppg_amp,
            clean_ppg_amp_ratio,
            time_since_cal_sec,
        ]
    )
    features = np.column_stack(feat_cols).astype(np.float32)
    if not np.all(np.isfinite(features)):
        raise AssertionError("Non-finite value detected in exported feature tensor!")

    return {
        "waveforms": waveforms_clean,
        "features": features,
        "feature_names": feature_names,
        "targets": targets,
        "target_names": list(TARGET_NAMES),
        "t_start_sec": clean_t_start,
        "vaso_active": clean_vaso_active,
        "cal_anchor": {
            "map_0": map_0,
            "sbp_0": sbp_0,
            "dbp_0": dbp_0,
            "ppg_amp_0": ppg_amp_0,
            "t_cal_sec": t_cal_sec,
            "nibp_map_0": None if math.isnan(nibp_map_0) else nibp_map_0,
            "nibp_map_0_offset_sec": None if math.isnan(nibp_map_0_offset_sec) else nibp_map_0_offset_sec,
            "cal_window_indices": [int(i) for i in cal_idx.tolist()],
        },
        "clean_columns": {
            "t_start_sec": clean_t_start,
            "vaso_active": clean_vaso_active,
            "map": clean_map,
            "sbp": clean_sbp,
            "dbp": clean_dbp,
            "delta_map": delta_map,
            "delta_sbp": delta_sbp,
            "delta_dbp": delta_dbp,
            "time_since_cal_sec": time_since_cal_sec,
            "ppg_amp": clean_ppg_amp,
            "ppg_amp_ratio": clean_ppg_amp_ratio,
            "ppf20_ce_10s": clean_ppf,
            "rftn_ce_10s": clean_rftn,
        },
    }
