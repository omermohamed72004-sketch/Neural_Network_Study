"""Phase 2 Automated 10-Second Window Signal Quality Index (SQI) Filter.

Evaluates non-overlapping 10-second windows (1,250 samples at 125 Hz) across ECG, PPG,
and ART against six explicit, individually tracked rejection flags:
  (a) nan_fail
  (b) flatline_fail
  (c) art_range_fail
  (d) art_damped_fail
  (e) spike_fail
  (f) ppg_quality_fail

Returns both a boolean `passed` mask and per-window bitmask + named flag dictionary
so downstream dataset builders can audit drop rates and physiological/vasopressor bias.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy import signal

# Explicit bit positions for each SQI failure flag
SQI_FLAG_BITS: dict[str, int] = {
    "nan_fail": 1 << 0,
    "flatline_fail": 1 << 1,
    "art_range_fail": 1 << 2,
    "art_damped_fail": 1 << 3,
    "spike_fail": 1 << 4,
    "ppg_quality_fail": 1 << 5,
}

SQI_FLAG_NAMES: tuple[str, ...] = tuple(SQI_FLAG_BITS.keys())

DEFAULT_SQI_CONFIG: dict[str, float] = {
    "window_sec": 10,
    "ecg_min_std": 0.01,
    "ppg_min_std": 0.05,
    "art_min_std": 2.0,
    "art_map_min_mmhg": 35.0,
    "art_map_max_mmhg": 180.0,
    "art_sbp_min_mmhg": 50.0,
    "art_sbp_max_mmhg": 240.0,
    "art_dbp_min_mmhg": 20.0,
    "art_dbp_max_mmhg": 140.0,
    "art_min_pulse_pressure_mmhg": 15.0,
    "art_max_diff_per_sample_mmhg": 35.0,
    "ecg_max_abs_zscore": 20.0,
    "ecg_max_clipped_fraction": 0.05,
    "ppg_min_amplitude": 0.2,
    "ppg_min_autocorr": 0.25,
    "ppg_hr_lag_min_sec": 0.30,
    "ppg_hr_lag_max_sec": 2.00,
    "ppg_hp_cutoff_hz": 0.40,
}


def _ppg_max_hr_autocorrelation(
    ppg_windows: np.ndarray,
    fs: int,
    lag_min_sec: float,
    lag_max_sec: float,
    hp_cutoff_hz: float,
) -> np.ndarray:
    """Compute max normalized unbiased autocorrelation in physiological HR lag range per window.

    Applies a gentle 2nd-order zero-phase high-pass filter (default 0.4 Hz) to remove DC
    and slow baseline wander so non-pulsatile drift cannot produce a spurious high correlation.
    """
    n_win, win_len = ppg_windows.shape
    out = np.zeros(n_win, dtype=np.float64)
    if n_win == 0 or win_len < 16:
        return out

    lag_min = max(1, int(round(lag_min_sec * fs)))
    lag_max = min(win_len - 2, int(round(lag_max_sec * fs)))
    if lag_min > lag_max:
        return out

    # Identify windows with all finite values and non-zero variance
    valid_mask = np.all(np.isfinite(ppg_windows), axis=1) & (np.std(ppg_windows, axis=1) > 1e-12)
    if not np.any(valid_mask):
        return out

    x = np.asarray(ppg_windows[valid_mask], dtype=np.float64)
    if 0.0 < hp_cutoff_hz < (fs / 2.0) and win_len > 15:
        sos = signal.butter(2, hp_cutoff_hz, btype="high", fs=fs, output="sos")
        x_hp = signal.sosfiltfilt(sos, x, axis=-1)
    else:
        x_hp = signal.detrend(x, axis=-1, type="linear")

    x_hp = x_hp - np.mean(x_hp, axis=-1, keepdims=True)
    energy = np.sum(x_hp * x_hp, axis=-1)
    nonzero_energy = energy > 1e-12

    max_acf_valid = np.zeros(x_hp.shape[0], dtype=np.float64)
    if np.any(nonzero_energy):
        z = x_hp[nonzero_energy]
        n_fft = 1 << (2 * win_len - 1).bit_length()
        spec = np.fft.rfft(z, n=n_fft, axis=-1)
        ac_full = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=-1)[:, :win_len]

        lags = np.arange(lag_min, lag_max + 1, dtype=np.float64)
        unbiased_scale = float(win_len) / (float(win_len) - lags)
        acf_band = (ac_full[:, lag_min : lag_max + 1] / energy[nonzero_energy, None]) * unbiased_scale[None, :]
        max_acf_valid[nonzero_energy] = np.max(acf_band, axis=-1)

    out[valid_mask] = max_acf_valid
    return out


def evaluate_case_sqi(
    ecg: np.ndarray,
    pleth: np.ndarray,
    art: np.ndarray,
    fs: int = 125,
    sqi_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Slice 125 Hz ECG, PPG, and ART into non-overlapping 10s windows and evaluate SQI gates.

    Args:
        ecg: 1D ECG array at `fs` Hz.
        pleth: 1D PPG (PLETH) array at `fs` Hz.
        art: 1D invasive arterial blood pressure (ART) array at `fs` Hz (mmHg).
        fs: Sampling frequency in Hz (default 125).
        sqi_config: Optional threshold overrides (merged over DEFAULT_SQI_CONFIG).

    Returns:
        Dictionary containing:
          - n_windows, window_sec, window_samples, window_starts_sec
          - passed: bool array of shape (n_windows,)
          - bitmask: uint8 array of shape (n_windows,)
          - flags: dict[flag_name -> bool array of shape (n_windows,)]
          - window_art_stats: dict with map, sbp (p98), dbp (p02), pp (p98 - p02) float32 arrays
          - window_ppg_amp: float32 array of shape (n_windows,) (p95 - p05)
          - window_ppg_autocorr: float32 array of shape (n_windows,)
    """
    cfg = dict(DEFAULT_SQI_CONFIG)
    if sqi_config:
        cfg.update(sqi_config)

    window_sec = int(cfg["window_sec"])
    win_samples = int(window_sec * fs)
    n_samples = min(len(ecg), len(pleth), len(art))
    n_windows = n_samples // win_samples

    if n_windows == 0:
        empty_bool = np.zeros(0, dtype=bool)
        empty_f32 = np.zeros(0, dtype=np.float32)
        return {
            "n_windows": 0,
            "window_sec": window_sec,
            "window_samples": win_samples,
            "window_starts_sec": np.zeros(0, dtype=np.int32),
            "passed": empty_bool.copy(),
            "bitmask": np.zeros(0, dtype=np.uint8),
            "flags": {name: empty_bool.copy() for name in SQI_FLAG_NAMES},
            "window_art_stats": {
                "map": empty_f32.copy(),
                "sbp": empty_f32.copy(),
                "dbp": empty_f32.copy(),
                "pp": empty_f32.copy(),
            },
            "window_ppg_amp": empty_f32.copy(),
            "window_ppg_autocorr": empty_f32.copy(),
        }

    total_used = n_windows * win_samples
    ecg_w = np.asarray(ecg[:total_used], dtype=np.float64).reshape(n_windows, win_samples)
    ppg_w = np.asarray(pleth[:total_used], dtype=np.float64).reshape(n_windows, win_samples)
    art_w = np.asarray(art[:total_used], dtype=np.float64).reshape(n_windows, win_samples)

    # (a) nan_fail: any non-finite value in ECG, PPG, or ART
    ecg_finite = np.all(np.isfinite(ecg_w), axis=1)
    ppg_finite = np.all(np.isfinite(ppg_w), axis=1)
    art_finite = np.all(np.isfinite(art_w), axis=1)
    nan_fail = ~(ecg_finite & ppg_finite & art_finite)

    # Prepare per-window ART stats (computed cleanly on finite windows; NaN otherwise)
    art_map = np.full(n_windows, np.nan, dtype=np.float64)
    art_sbp = np.full(n_windows, np.nan, dtype=np.float64)
    art_dbp = np.full(n_windows, np.nan, dtype=np.float64)
    art_pp = np.full(n_windows, np.nan, dtype=np.float64)

    # Also compute ART stats on windows that have at least some finite ART samples so
    # bias audits can inspect MAP even if ECG/PPG had a NaN
    art_any_finite = np.any(np.isfinite(art_w), axis=1)
    if np.any(art_finite):
        af = art_w[art_finite]
        art_map[art_finite] = np.mean(af, axis=1)
        q_art = np.percentile(af, [2.0, 98.0], axis=1)
        art_dbp[art_finite] = q_art[0]
        art_sbp[art_finite] = q_art[1]
        art_pp[art_finite] = q_art[1] - q_art[0]

    partial_art = art_any_finite & ~art_finite
    if np.any(partial_art):
        for idx in np.flatnonzero(partial_art):
            vals = art_w[idx]
            vals = vals[np.isfinite(vals)]
            art_map[idx] = float(np.mean(vals))
            art_dbp[idx], art_sbp[idx] = np.percentile(vals, [2.0, 98.0])
            art_pp[idx] = art_sbp[idx] - art_dbp[idx]

    # (b) flatline_fail: std below threshold on ECG, PPG, or ART
    flatline_fail = np.zeros(n_windows, dtype=bool)
    ecg_std = np.full(n_windows, np.nan, dtype=np.float64)
    ppg_std = np.full(n_windows, np.nan, dtype=np.float64)
    art_std = np.full(n_windows, np.nan, dtype=np.float64)

    if np.any(ecg_finite):
        ecg_std[ecg_finite] = np.std(ecg_w[ecg_finite], axis=1)
        flatline_fail[ecg_finite] |= ecg_std[ecg_finite] < float(cfg["ecg_min_std"])
    if np.any(ppg_finite):
        ppg_std[ppg_finite] = np.std(ppg_w[ppg_finite], axis=1)
        flatline_fail[ppg_finite] |= ppg_std[ppg_finite] < float(cfg["ppg_min_std"])
    if np.any(art_finite):
        art_std[art_finite] = np.std(art_w[art_finite], axis=1)
        flatline_fail[art_finite] |= art_std[art_finite] < float(cfg["art_min_std"])

    # (c) art_range_fail: MAP outside [35, 180], p98 outside [50, 240], or p02 outside [20, 140]
    art_range_fail = np.zeros(n_windows, dtype=bool)
    if np.any(art_finite):
        m = art_map[art_finite]
        s = art_sbp[art_finite]
        d = art_dbp[art_finite]
        art_range_fail[art_finite] = (
            (m < float(cfg["art_map_min_mmhg"]))
            | (m > float(cfg["art_map_max_mmhg"]))
            | (s < float(cfg["art_sbp_min_mmhg"]))
            | (s > float(cfg["art_sbp_max_mmhg"]))
            | (d < float(cfg["art_dbp_min_mmhg"]))
            | (d > float(cfg["art_dbp_max_mmhg"]))
        )

    # (d) art_damped_fail: pulse pressure (p98 - p02) < 15.0 mmHg
    art_damped_fail = np.zeros(n_windows, dtype=bool)
    if np.any(art_finite):
        art_damped_fail[art_finite] = art_pp[art_finite] < float(cfg["art_min_pulse_pressure_mmhg"])

    # (e) spike_fail: ART max(|diff|) > 35 mmHg/sample OR ECG max(|z|) > 20 OR >5% ECG clipped
    spike_fail = np.zeros(n_windows, dtype=bool)
    if np.any(art_finite):
        max_art_diff = np.max(np.abs(np.diff(art_w[art_finite], axis=1)), axis=1)
        spike_fail[art_finite] |= max_art_diff > float(cfg["art_max_diff_per_sample_mmhg"])

    ecg_checkable = ecg_finite & (ecg_std > 1e-12)
    if np.any(ecg_checkable):
        ec = ecg_w[ecg_checkable]
        ec_mean = np.mean(ec, axis=1, keepdims=True)
        ec_std = ecg_std[ecg_checkable][:, None]
        max_z = np.max(np.abs((ec - ec_mean) / ec_std), axis=1)

        # Clipping / rail saturation: >5% of samples pinned at window min or max rail
        ec_min = np.min(ec, axis=1, keepdims=True)
        ec_max = np.max(ec, axis=1, keepdims=True)
        tol = np.maximum(1e-6, 1e-4 * (ec_max - ec_min))
        clipped_frac = np.mean(
            (np.abs(ec - ec_max) <= tol) | (np.abs(ec - ec_min) <= tol),
            axis=1,
        )
        spike_fail[ecg_checkable] |= (max_z > float(cfg["ecg_max_abs_zscore"])) | (
            clipped_frac > float(cfg["ecg_max_clipped_fraction"])
        )

    # (f) ppg_quality_fail: amplitude (p95 - p05) < threshold OR autocorrelation < threshold
    ppg_amp = np.full(n_windows, np.nan, dtype=np.float64)
    ppg_autocorr = np.zeros(n_windows, dtype=np.float64)
    ppg_quality_fail = np.zeros(n_windows, dtype=bool)

    if np.any(ppg_finite):
        q_ppg = np.percentile(ppg_w[ppg_finite], [5.0, 95.0], axis=1)
        ppg_amp[ppg_finite] = q_ppg[1] - q_ppg[0]
        ppg_autocorr = _ppg_max_hr_autocorrelation(
            ppg_w,
            fs=fs,
            lag_min_sec=float(cfg["ppg_hr_lag_min_sec"]),
            lag_max_sec=float(cfg["ppg_hr_lag_max_sec"]),
            hp_cutoff_hz=float(cfg["ppg_hp_cutoff_hz"]),
        )
        ppg_quality_fail[ppg_finite] = (ppg_amp[ppg_finite] < float(cfg["ppg_min_amplitude"])) | (
            ppg_autocorr[ppg_finite] < float(cfg["ppg_min_autocorr"])
        )

    flags: dict[str, np.ndarray] = {
        "nan_fail": nan_fail,
        "flatline_fail": flatline_fail,
        "art_range_fail": art_range_fail,
        "art_damped_fail": art_damped_fail,
        "spike_fail": spike_fail,
        "ppg_quality_fail": ppg_quality_fail,
    }

    bitmask = np.zeros(n_windows, dtype=np.uint8)
    for name, bit in SQI_FLAG_BITS.items():
        bitmask |= np.where(flags[name], np.uint8(bit), np.uint8(0))

    passed = bitmask == 0
    window_starts_sec = (np.arange(n_windows, dtype=np.int32) * window_sec)

    return {
        "n_windows": int(n_windows),
        "window_sec": window_sec,
        "window_samples": win_samples,
        "window_starts_sec": window_starts_sec,
        "passed": passed,
        "bitmask": bitmask,
        "flags": flags,
        "window_art_stats": {
            "map": art_map.astype(np.float32),
            "sbp": art_sbp.astype(np.float32),
            "dbp": art_dbp.astype(np.float32),
            "pp": art_pp.astype(np.float32),
        },
        "window_ppg_amp": ppg_amp.astype(np.float32),
        "window_ppg_autocorr": ppg_autocorr.astype(np.float32),
    }
