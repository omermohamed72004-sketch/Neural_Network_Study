"""Offline unit tests for Phase 2: SQI window filtering, KVO-filtered drug features,
BP_0 calibration anchors, cohort selection, leak-free 5-fold CV, and dataset export.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (
    apply_kvo_filter,
    build_feature_names,
    extract_all_window_drug_context,
    extract_case_clean_dataset,
    find_nearest_nibp_mbp,
)
from src.sqi import SQI_FLAG_BITS, SQI_FLAG_NAMES, evaluate_case_sqi
from src.vitaldb_utils import load_config, save_pilot_shard


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_clean_window(
    fs: int = 125,
    window_sec: int = 10,
    hr_hz: float = 1.2,
    art_map: float = 90.0,
    art_pp: float = 44.0,
    ppg_amp: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic 10s clean pulsatile ECG, PPG, and ART window at 125 Hz."""
    n = fs * window_sec
    t = np.arange(n, dtype=np.float64) / fs
    phase = (t * hr_hz) % 1.0

    # Synthetic ECG: narrow R-peak + smaller T-wave (realistic QRS crest factor ~5)
    ecg = (
        1.0 * np.exp(-0.5 * ((phase - 0.20) / 0.018) ** 2)
        + 0.25 * np.exp(-0.5 * ((phase - 0.50) / 0.06) ** 2)
        - 0.15 * np.exp(-0.5 * ((phase - 0.16) / 0.012) ** 2)
    )
    # Synthetic PPG: clean pulsatile systolic + dicrotic wave
    ppg_unit = np.sin(2.0 * np.pi * hr_hz * t) + 0.3 * np.sin(4.0 * np.pi * hr_hz * t - 0.5)
    ppg = 50.0 + (ppg_amp / (np.percentile(ppg_unit, 95) - np.percentile(ppg_unit, 5))) * ppg_unit

    # Synthetic ART: exact target MAP and pulse pressure (p98 - p02)
    art_unit = np.sin(2.0 * np.pi * hr_hz * t) + 0.25 * np.sin(4.0 * np.pi * hr_hz * t - 0.4)
    art_unit = art_unit - np.mean(art_unit)
    unit_pp = np.percentile(art_unit, 98) - np.percentile(art_unit, 2)
    art = art_map + (art_pp / unit_pp) * art_unit

    return ecg.astype(np.float32), ppg.astype(np.float32), art.astype(np.float32)


# ---------------------------------------------------------------------------
# (a) SQI gates: catch every target artifact while passing clean waveforms
# ---------------------------------------------------------------------------


def test_sqi_gates_catch_each_artifact_and_pass_clean_pulsatile_windows() -> None:
    """Every SQI rejection flag catches its target artifact; clean & vasoconstricted PPG pass."""
    fs = 125
    rng = np.random.default_rng(123)

    windows_ecg = []
    windows_ppg = []
    windows_art = []

    # 0: Clean baseline physiological window
    e0, p0, a0 = _make_clean_window(art_map=90.0, art_pp=45.0, ppg_amp=20.0)
    windows_ecg.append(e0)
    windows_ppg.append(p0)
    windows_art.append(a0)

    # 1: NaN artifact in PPG
    e1, p1, a1 = _make_clean_window()
    p1[500] = np.nan
    windows_ecg.append(e1)
    windows_ppg.append(p1)
    windows_art.append(a1)

    # 2: Flatline artifact (disconnected ECG lead + zeroed ART)
    e2, p2, a2 = _make_clean_window()
    e2[:] = 0.0
    windows_ecg.append(e2)
    windows_ppg.append(p2)
    windows_art.append(a2)

    # 3: ART out-of-range (severe non-physiological MAP = 22 mmHg < 35)
    e3, p3, a3 = _make_clean_window(art_map=22.0, art_pp=20.0)
    windows_ecg.append(e3)
    windows_ppg.append(p3)
    windows_art.append(a3)

    # 4: Damped ART catheter (MAP = 85 mmHg, pulse pressure = 8 mmHg < 15 mmHg)
    e4, p4, a4 = _make_clean_window(art_map=85.0, art_pp=8.0)
    windows_ecg.append(e4)
    windows_ppg.append(p4)
    windows_art.append(a4)

    # 5: ART flush spike (> 35 mmHg/sample jump)
    e5, p5, a5 = _make_clean_window(art_map=90.0, art_pp=40.0)
    a5[600:605] += 65.0
    windows_ecg.append(e5)
    windows_ppg.append(p5)
    windows_art.append(a5)

    # 6: ECG diathermy impulse spike (max |z_ecg| > 20)
    e6, p6, a6 = _make_clean_window()
    e6[400] = 25.0  # single-sample massive diathermy arc -> |z| > 25
    windows_ecg.append(e6)
    windows_ppg.append(p6)
    windows_art.append(a6)

    # 7: ECG rail clipping (> 5% saturated at max rail)
    e7, p7, a7 = _make_clean_window()
    e7[100:250] = 2.0  # 150 / 1250 = 12% clipped at exact max rail
    windows_ecg.append(e7)
    windows_ppg.append(p7)
    windows_art.append(a7)

    # 8: Dead / pure white-noise PPG (no cardiac pulsatility -> autocorr fail)
    e8, p8, a8 = _make_clean_window()
    p8 = (50.0 + rng.normal(0.0, 3.0, size=len(p8))).astype(np.float32)
    windows_ecg.append(e8)
    windows_ppg.append(p8)
    windows_art.append(a8)

    # 9: Vasoconstricted low-amplitude BUT clean pulsatile PPG (must PASS!)
    e9, p9, a9 = _make_clean_window(art_map=60.0, art_pp=30.0, ppg_amp=1.0)
    windows_ecg.append(e9)
    windows_ppg.append(p9)
    windows_art.append(a9)

    ecg = np.concatenate(windows_ecg)
    ppg = np.concatenate(windows_ppg)
    art = np.concatenate(windows_art)

    res = evaluate_case_sqi(ecg, ppg, art, fs=fs)
    flags = res["flags"]

    assert res["n_windows"] == 10
    assert res["passed"][0] and res["bitmask"][0] == 0
    assert not res["passed"][1] and flags["nan_fail"][1]
    assert not res["passed"][2] and flags["flatline_fail"][2]
    assert not res["passed"][3] and flags["art_range_fail"][3]
    assert not res["passed"][4] and flags["art_damped_fail"][4]
    assert not res["passed"][5] and flags["spike_fail"][5]
    assert not res["passed"][6] and flags["spike_fail"][6]
    assert not res["passed"][7] and flags["spike_fail"][7]
    assert not res["passed"][8] and flags["ppg_quality_fail"][8]
    assert res["passed"][9] and res["bitmask"][9] == 0

    # Verify bitmask consistency with named flags dict
    reconstructed = np.zeros(10, dtype=np.uint8)
    for name in SQI_FLAG_NAMES:
        reconstructed |= np.where(flags[name], np.uint8(SQI_FLAG_BITS[name]), np.uint8(0))
    assert np.array_equal(res["bitmask"], reconstructed)


# ---------------------------------------------------------------------------
# (b) KVO filter, 5m / 15m rolling means, weight normalization, & vaso_active
# ---------------------------------------------------------------------------


def test_kvo_filter_rolling_means_weight_normalization_and_missing_weight() -> None:
    """0.1 mL/hr KVO is zeroed; >=1.0 mL/hr sparse 0.5 Hz infusion normalizes accurately."""
    duration_sec = 1800  # 30 minutes = 180 ten-second windows
    weight_kg = 80.0
    win_starts = np.arange(0, duration_sec, 10, dtype=np.int32)

    # NEPI_RATE: 0.1 mL/hr KVO standby for [0, 300), 8.0 mL/hr at 0.5 Hz for [300, 1200), 0.0 after
    nepi_raw = np.full(duration_sec, np.nan, dtype=np.float32)
    nepi_raw[0:300:2] = 0.1
    nepi_raw[300:1200:2] = 8.0
    nepi_raw[1200:1800:2] = 0.0

    # Verify apply_kvo_filter directly
    nepi_kvo = apply_kvo_filter(nepi_raw, max_gap_sec=10, kvo_threshold_ml_hr=1.0)
    assert np.all(nepi_kvo[:300] == 0.0), "KVO standby 0.1 mL/hr must be zeroed."
    assert np.all(nepi_kvo[300:1200] == 8.0), "0.5 Hz active infusion must be filled and preserved."
    assert np.all(nepi_kvo[1200:] == 0.0)

    # Also include EPI_RATE=0 and anaesthetic CE tracks (RFTN50_CE + PPF20_CE)
    ppf_raw = np.full(duration_sec, 3.2, dtype=np.float32)
    rftn_raw = np.full(duration_sec, np.nan, dtype=np.float32)
    rftn_raw[0:duration_sec:2] = 4.5

    drugs = {
        "Orchestra/NEPI_RATE": nepi_raw,
        "Orchestra/EPI_RATE": np.zeros(duration_sec, dtype=np.float32),
        "Orchestra/PPF20_CE": ppf_raw,
        "Orchestra/RFTN50_CE": rftn_raw,
    }

    ctx = extract_all_window_drug_context(
        drugs_1hz=drugs,
        duration_sec=duration_sec,
        window_starts_sec=win_starts,
        window_sec=10,
        weight_kg=weight_kg,
    )

    assert not ctx["weight_missing"]
    assert ctx["total_active_vaso_seconds"] == 900
    af = ctx["agent_features"]

    # Window 10: t = [100, 110) during 0.1 mL/hr KVO standby -> strictly 0 and inactive
    assert af["nepi_rate_10s"][10] == pytest.approx(0.0)
    assert af["nepi_rate_5m"][10] == pytest.approx(0.0)
    assert not ctx["vaso_active"][10]

    # Window 59: t = [590, 600) -> exactly 300s (5 min) into 8.0 mL/hr (0.1 mL/kg/hr) infusion
    assert af["nepi_rate_10s"][59] == pytest.approx(0.1, abs=1e-5)
    assert af["nepi_rate_5m"][59] == pytest.approx(0.1, abs=1e-5)
    assert af["nepi_rate_15m"][59] == pytest.approx(0.1 * (300.0 / 900.0), abs=1e-5)
    assert af["epi_rate_10s"][59] == pytest.approx(0.0), "NEPI must not bleed into EPI."
    assert ctx["vaso_active"][59]

    # Window 119: t = [1190, 1200) -> full 15 min into infusion
    assert af["nepi_rate_15m"][119] == pytest.approx(0.1, abs=1e-5)

    # Window 123: t = [1230, 1240) -> 30s after stopping (within 60s lookback -> vaso_active True)
    assert af["nepi_rate_10s"][123] == pytest.approx(0.0)
    assert ctx["vaso_active"][123]

    # Window 130: t = [1300, 1310) -> 100s after stopping (outside 60s lookback -> vaso_active False)
    assert not ctx["vaso_active"][130]

    # Anaesthetic CE 10s means
    assert ctx["ppf20_ce_10s"][59] == pytest.approx(3.2, abs=1e-4)
    assert ctx["rftn_ce_10s"][59] == pytest.approx(4.5, abs=1e-4)

    # Missing weight: zero-rate windows/agents stay 0.0 (never NaN); active windows become NaN
    ctx_nowt = extract_all_window_drug_context(
        drugs_1hz=drugs,
        duration_sec=duration_sec,
        window_starts_sec=win_starts,
        window_sec=10,
        weight_kg=None,
    )
    assert ctx_nowt["weight_missing"]
    assert np.all(ctx_nowt["agent_features"]["epi_rate_10s"] == 0.0), "Zero-rate agents must stay 0.0."
    assert ctx_nowt["agent_features"]["nepi_rate_10s"][10] == pytest.approx(0.0), "KVO/zero windows stay 0.0."
    assert np.isnan(ctx_nowt["agent_features"]["nepi_rate_10s"][59]), "Active rate with missing weight is NaN."
    assert bool(ctx_nowt["vaso_active"][59]) is True


# ---------------------------------------------------------------------------
# (c) Calibration BP_0 anchor, exact delta_map targets, & ART exclusion
# ---------------------------------------------------------------------------


def test_calibration_bp0_strict_postcal_nibp_gate_and_ppg_ratio_clipping() -> None:
    """BP_0 uses first 3 clean windows; exports ONLY post-cal windows with time_since_cal>=0;
    NIBP gate enforces [35, 180] mmHg; ppg_amp_ratio is clipped to [0.05, 10.0]; no NaNs in features.
    """
    fs = 125
    n_total_win = 25  # 2 corrupted + 3 calibration + 20 strictly post-calibration
    clean_maps = [80.0, 90.0, 100.0] + [115.0] * 10 + [60.0] * 10

    ecgs, ppgs, arts = [], [], []
    # First 2 windows corrupted (NaN & flatline) -> must be skipped by BP_0
    e_bad1, p_bad1, a_bad1 = _make_clean_window(art_map=150.0)
    a_bad1[100] = np.nan
    e_bad2, p_bad2, a_bad2 = _make_clean_window(art_map=160.0)
    e_bad2[:] = 0.0
    ecgs.extend([e_bad1, e_bad2])
    ppgs.extend([p_bad1, p_bad2])
    arts.extend([a_bad1, a_bad2])

    # Baseline ppg_amp = 10.0 on first 3 clean windows; window 3 has ppg_amp = 200.0 (ratio 20 -> clipped to 10.0);
    # window 4 has ppg_amp = 0.25 (ratio 0.025 -> clipped to 0.05)
    ppg_amps = [10.0, 10.0, 10.0, 200.0, 0.25] + [10.0] * 18
    for m, pa in zip(clean_maps, ppg_amps):
        e, p, a = _make_clean_window(art_map=m, art_pp=40.0, ppg_amp=pa)
        ecgs.append(e)
        ppgs.append(p)
        arts.append(a)

    ecg = np.concatenate(ecgs)
    ppg = np.concatenate(ppgs)
    art = np.concatenate(arts)
    duration_sec = n_total_win * 10

    # Calibration windows are indices [2, 3, 4] (t_start = 20, 30, 40) -> t_cal_sec = 40 + 10 = 50.0s
    # Inject non-physiological NIBP readings closer to t=50s (15 mmHg and 210 mmHg) which MUST be ignored!
    nibp_mbp = np.full(duration_sec, np.nan, dtype=np.float32)
    nibp_mbp[51] = 15.0   # < 35 -> must reject
    nibp_mbp[52] = 210.0  # > 180 -> must reject
    nibp_mbp[65] = 88.5   # valid in [35, 180], offset = +15s from t_cal_sec=50.0

    shard = {
        "ecg": ecg,
        "pleth": ppg,
        "art": art,
        "drugs": {},
        "nibp": {"Solar8000/NIBP_MBP": nibp_mbp},
        "fs_waveform": fs,
        "duration_sec": duration_sec,
        "metadata": {"caseid": 1, "subjectid": 100, "weight": 70.0},
    }

    sqi_res = evaluate_case_sqi(ecg, ppg, art, fs=fs)
    assert int(np.sum(sqi_res["passed"])) == 23

    drug_ctx = extract_all_window_drug_context(
        drugs_1hz={},
        duration_sec=duration_sec,
        window_starts_sec=sqi_res["window_starts_sec"],
        window_sec=10,
        weight_kg=70.0,
    )
    clean_ds = extract_case_clean_dataset(shard, sqi_res, drug_ctx)
    assert clean_ds is not None

    # Strictly post-calibration export: 23 clean - 3 cal = 20 exported windows; ART excluded!
    assert clean_ds["waveforms"].shape == (20, 2, 1250)
    assert clean_ds["waveforms"].dtype == np.float32
    assert clean_ds["features"].shape == (20, len(build_feature_names()))
    assert np.all(np.isfinite(clean_ds["features"]))

    cal = clean_ds["cal_anchor"]
    assert cal["cal_window_indices"] == [2, 3, 4]
    assert cal["t_cal_sec"] == pytest.approx(50.0)
    assert cal["map_0"] == pytest.approx(90.0, abs=0.05)
    assert cal["nibp_map_0"] == pytest.approx(88.5)
    assert cal["nibp_map_0_offset_sec"] == pytest.approx(15.0)

    cols = clean_ds["clean_columns"]
    assert np.all(cols["time_since_cal_sec"] >= 0.0)
    assert cols["time_since_cal_sec"][0] == pytest.approx(0.0)  # window 5 starts at 50s == t_cal_sec
    assert np.allclose(cols["delta_map"], cols["map"] - cal["map_0"], atol=1e-4)
    assert cols["delta_map"][0] == pytest.approx(25.0, abs=0.05)   # 115 - 90
    assert cols["delta_map"][10] == pytest.approx(-30.0, abs=0.05) # 60 - 90

    # Verify ppg_amp_ratio clipping to [0.05, 10.0]
    assert cols["ppg_amp_ratio"][0] == pytest.approx(10.0)
    assert cols["ppg_amp_ratio"][1] == pytest.approx(0.05)
    assert float(np.min(cols["ppg_amp_ratio"])) >= 0.05
    assert float(np.max(cols["ppg_amp_ratio"])) <= 10.0

    # Nearest NIBP outside +/- 15 min or outside [35, 180] returns NaN
    nibp_far, off_far = find_nearest_nibp_mbp(
        {"Solar8000/NIBP_MBP": np.concatenate([np.full(1200, np.nan), np.array([92.0])])},
        t_cal_sec=50.0,
        max_offset_sec=900.0,
    )
    assert np.isnan(nibp_far) and np.isnan(off_far)

    # Case with only 22 total clean windows (3 cal + 19 post-cal < 20) is skipped
    sqi_22 = evaluate_case_sqi(ecg[: 24 * 10 * fs], ppg[: 24 * 10 * fs], art[: 24 * 10 * fs], fs=fs)
    drug_22 = extract_all_window_drug_context(
        drugs_1hz={},
        duration_sec=240,
        window_starts_sec=sqi_22["window_starts_sec"],
        window_sec=10,
        weight_kg=70.0,
    )
    assert extract_case_clean_dataset(shard, sqi_22, drug_22) is None

    # Control case with missing weight exports cleanly with 0.0 rates & all finite features
    drug_ctrl_nowt = extract_all_window_drug_context(
        drugs_1hz={},
        duration_sec=duration_sec,
        window_starts_sec=sqi_res["window_starts_sec"],
        window_sec=10,
        weight_kg=None,
    )
    clean_ctrl_nowt = extract_case_clean_dataset(shard, sqi_res, drug_ctrl_nowt)
    assert clean_ctrl_nowt is not None
    assert np.all(np.isfinite(clean_ctrl_nowt["features"]))

    # Active-vasopressor case with missing weight MUST be skipped (returns None)
    drug_vaso_nowt = extract_all_window_drug_context(
        drugs_1hz={"Orchestra/NEPI_RATE": np.full(duration_sec, 5.0, dtype=np.float32)},
        duration_sec=duration_sec,
        window_starts_sec=sqi_res["window_starts_sec"],
        window_sec=10,
        weight_kg=None,
    )
    assert extract_case_clean_dataset(shard, sqi_res, drug_vaso_nowt) is None


# ---------------------------------------------------------------------------
# (d) 5-fold CV strictly enforces zero subjectid leakage across multi-case subjects
# ---------------------------------------------------------------------------


def test_5fold_cv_zero_subject_leakage_with_multi_case_subjects() -> None:
    """StratifiedGroupKFold puts all caseids of each subjectid into a single fold with zero overlap."""
    build_mod = _load_script_module("build_dataset_mod", "scripts/04_build_dataset.py")

    records = []
    cid = 1
    depts = ["General surgery", "Thoracic surgery", "Gynecology"]
    # 25 unique subjects; first 10 subjects each have 2–3 separate surgeries (caseids)
    for subj_i in range(25):
        n_cases_for_subj = 3 if subj_i < 5 else (2 if subj_i < 10 else 1)
        has_vaso = subj_i < 10
        dept = depts[subj_i % len(depts)]
        for _ in range(n_cases_for_subj):
            records.append(
                {
                    "caseid": cid,
                    "subjectid": 5000 + subj_i,
                    "has_active_vaso_ge_5min": has_vaso,
                    "department": dept,
                }
            )
            cid += 1

    folds_a = build_mod.assign_stratified_group_folds(records, n_splits=5, seed=42)
    folds_b = build_mod.assign_stratified_group_folds(records, n_splits=5, seed=42)

    assert folds_a == folds_b, "5-fold CV must be deterministic."
    assert len(folds_a) == len(records)
    assert set(folds_a.values()) == {0, 1, 2, 3, 4}

    # Verify EVERY subjectid maps to exactly 1 fold (zero leakage!)
    subj_to_folds: dict[int, set[int]] = {}
    for rec in records:
        subj_to_folds.setdefault(rec["subjectid"], set()).add(folds_a[rec["caseid"]])

    for sid, fold_set in subj_to_folds.items():
        assert len(fold_set) == 1, f"Subject {sid} leaked across folds {fold_set}!"


# ---------------------------------------------------------------------------
# (e) Phase 2 cohort filtering & end-to-end dataset builder offline smoke test
# ---------------------------------------------------------------------------


def test_phase2_cohort_selection_excludes_dilators_boluses_and_vaso_subjects() -> None:
    """03_cache_cohort selects all vaso-rate core cases & clean unique-subject controls."""
    cache_mod = _load_script_module("cache_cohort_mod", "scripts/03_cache_cohort.py")
    core_tracks = ["SNUADC/ECG_II", "SNUADC/PLETH", "SNUADC/ART"]
    vaso_rates = [
        "Orchestra/PHEN_RATE",
        "Orchestra/NEPI_RATE",
        "Orchestra/DOPA_RATE",
        "Orchestra/EPI_RATE",
        "Orchestra/VASO_RATE",
        "Orchestra/DOBU_RATE",
    ]

    cases_df = pd.DataFrame(
        [
            {"caseid": 1, "subjectid": 100, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},
            {"caseid": 2, "subjectid": 100, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},  # same subj as vaso 1!
            {"caseid": 3, "subjectid": 200, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},  # NTG vasodilator
            {"caseid": 4, "subjectid": 201, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},  # MRN inodilator
            {"caseid": 5, "subjectid": 202, "intraop_phe": 50.0, "intraop_eph": 0.0, "intraop_epi": 0.0}, # bolus phe
            {"caseid": 6, "subjectid": 300, "intraop_phe": 0.0, "intraop_eph": np.nan, "intraop_epi": 0.0},
            {"caseid": 7, "subjectid": 300, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},  # dup control subj
            {"caseid": 8, "subjectid": 301, "intraop_phe": 0.0, "intraop_eph": 0.0, "intraop_epi": 0.0},
        ]
    )
    trk_rows = [{"caseid": c, "tname": t} for c in range(1, 9) for t in core_tracks]
    trk_rows += [
        {"caseid": 1, "tname": "Orchestra/NEPI_RATE"},
        {"caseid": 3, "tname": "Orchestra/NTG_RATE"},
        {"caseid": 4, "tname": "Orchestra/MRN_RATE"},
    ]
    trks_df = pd.DataFrame(trk_rows)

    vaso_cases, control_pool, bolus_cols = cache_mod.select_phase2_cohort_candidates(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_tracks,
        vaso_rate_tracks=vaso_rates,
        all_vaso_tracks=vaso_rates,
        vasodilator_exclude_keywords=("NTG", "NPS", "MRN", "DTZ"),
        seed=42,
    )

    assert [c["caseid"] for c in vaso_cases] == [1]
    assert set(bolus_cols) == {"intraop_phe", "intraop_eph", "intraop_epi"}
    # Only subjects 300 (1 case) and 301 survive in control_pool (cases 2, 3, 4, 5 excluded!)
    ctrl_sids = [c["subjectid"] for c in control_pool]
    assert set(ctrl_sids) == {300, 301}
    assert len(ctrl_sids) == 2


def test_pilot_shard_reuse_copies_into_cohort_shards(tmp_path: Path) -> None:
    """03_cache_cohort copies reusable pilot_shards into cohort_shards without redownloading."""
    cache_mod = _load_script_module("cache_cohort_mod", "scripts/03_cache_cohort.py")
    pilot_dir = tmp_path / "pilot_shards"
    cohort_dir = tmp_path / "cohort_shards"

    e, p, a = _make_clean_window(art_map=85.0, art_pp=40.0, ppg_amp=18.0)
    # 70s valid waveform (> 60s threshold)
    save_pilot_shard(
        output_path=pilot_dir / "case_42.npz",
        ecg=np.tile(e, 7),
        pleth=np.tile(p, 7),
        art=np.tile(a, 7),
        drugs_1hz={},
        nibp_1hz={},
        metadata={"caseid": 42, "subjectid": 4200, "cohort_group": "control"},
    )

    orig_loader = cache_mod.load_vitaldb_case_synchronized
    try:
        def _must_not_download(**kwargs):
            raise AssertionError("Should have reused pilot shard without downloading!")

        cache_mod.load_vitaldb_case_synchronized = _must_not_download
        res = cache_mod._cache_single_case(
            item={
                "caseid": 42,
                "subjectid": 4200,
                "cohort_group": "control",
                "intraop_vasopressor_boluses": {},
                "row": {"caseid": 42, "subjectid": 4200},
            },
            case_drug_tracks=[],
            case_nibp_tracks=[],
            core_map={"ecg": "SNUADC/ECG_II", "pleth": "SNUADC/PLETH", "art": "SNUADC/ART"},
            pilot_shards_dir=pilot_dir,
            cohort_shards_dir=cohort_dir,
            fs_in=500,
            fs_out=125,
            lowrate_fs=1,
            downsample_kwargs={"method": "butter_sosfiltfilt", "butter_order": 8, "butter_cutoff_hz": 50.0},
            min_valid_core_sec=60.0,
            overwrite=False,
        )
        assert res["status"] == "reused_pilot_shard"
        assert (cohort_dir / "case_42.npz").exists()
    finally:
        cache_mod.load_vitaldb_case_synchronized = orig_loader


def test_build_dataset_end_to_end_offline_and_bias_audit_json(tmp_path: Path) -> None:
    """End-to-end 04_build_dataset run produces processed shards, parquet index, zero warnings,
    strictly post-calibration windows, finite feature tensors, and skipped missing-weight vaso logging.
    """
    build_mod = _load_script_module("build_dataset_mod", "scripts/04_build_dataset.py")
    config = load_config(REPO_ROOT / "configs" / "phase2.yaml")

    cohort_dir = tmp_path / "cohort_shards"
    processed_dir = tmp_path / "processed" / "cases"
    index_parquet = tmp_path / "processed" / "windows_index.parquet"
    sqi_report = tmp_path / "artifacts" / "phase2_sqi_report.json"

    shard_paths = []
    # Create 11 kept cases (10 unique subjects: 5 vaso + 5 control, with 1 multi-case subject,
    # including 1 control missing weight that MUST stay kept with 0.0 rates),
    # PLUS 1 short-clean-window case (skipped) and 1 active-vaso missing-weight case (skipped)!
    case_specs = [
        # (cid, sid, n_win, is_vaso, weight, dept)
        (100, 1000, 25, True, 75.0, "General surgery"),
        (101, 1001, 25, True, 72.0, "Thoracic surgery"),
        (102, 1002, 25, True, 68.0, "General surgery"),
        (103, 1003, 25, True, 80.0, "Urology"),
        (104, 1004, 25, True, 70.0, "General surgery"),
        (105, 1000, 25, True, 75.0, "General surgery"),  # multi-case subject 1000
        (106, 2000, 25, False, 65.0, "Gynecology"),
        (107, 2001, 25, False, 70.0, "General surgery"),
        (108, 2002, 25, False, 60.0, "Thoracic surgery"),
        (109, 2003, 25, False, 82.0, "General surgery"),
        (110, 2004, 25, False, None, "Ophthalmology"),   # control missing weight -> KEPT with 0.0 rates
        (111, 3000, 5, False, 70.0, "General surgery"),  # < 20 post-cal clean -> SKIPPED
        (112, 3001, 25, True, None, "General surgery"),  # active vaso missing weight -> SKIPPED
    ]

    for cid, sid, n_win, is_vaso, wt, dept in case_specs:
        dur = n_win * 10
        ecgs, ppgs, arts = [], [], []
        for w in range(n_win):
            # Include hypotensive physiological windows (MAP=55) and 1 NaN window
            m = 55.0 if (w in (6, 7, 8)) else 88.0
            e, p, a = _make_clean_window(art_map=m, art_pp=35.0, ppg_amp=18.0)
            if n_win == 25 and w == 12:
                p[10] = np.nan  # 1 rejected NaN -> 24 clean = 3 cal + 21 exported post-cal
            ecgs.append(e)
            ppgs.append(p)
            arts.append(a)

        drugs = {}
        if is_vaso:
            drugs["Orchestra/NEPI_RATE"] = np.full(dur, 5.0, dtype=np.float32)

        sp = cohort_dir / f"case_{cid}.npz"
        save_pilot_shard(
            output_path=sp,
            ecg=np.concatenate(ecgs),
            pleth=np.concatenate(ppgs),
            art=np.concatenate(arts),
            drugs_1hz=drugs,
            nibp_1hz={},
            metadata={
                "caseid": cid,
                "subjectid": sid,
                "weight": wt,
                "age": 60.0,
                "sex": "M",
                "department": dept,
                "cohort_group": "vasopressor" if is_vaso else "control",
            },
        )
        shard_paths.append(sp)

    report = build_mod.build_processed_dataset_from_shards(
        shard_paths=shard_paths,
        processed_shards_dir=processed_dir,
        windows_index_path=index_parquet,
        sqi_report_path=sqi_report,
        config=config,
        repo_root=tmp_path,
    )

    assert report["overview"]["total_cases_loaded"] == 13
    assert report["overview"]["cases_kept"] == 11
    assert report["overview"]["cases_skipped"] == 2
    assert report["skipped_missing_weight_vaso_cases"] == [112]
    assert report["cv_5fold_summary"]["zero_subject_leakage_verified"] is True

    # Verify parquet index: 11 kept cases x 21 strictly post-calibration windows each = 231 rows
    idx_df = pd.read_parquet(index_parquet)
    assert len(idx_df) == 11 * 21
    assert (idx_df["time_since_cal_sec"] >= 0.0).all()
    subj_fold_counts = idx_df.groupby("subjectid")["fold"].nunique()
    assert (subj_fold_counts == 1).all()

    # Verify bias audit populated for both vaso_active and hypotensive regimes
    ba_v = report["critical_bias_audit"]["vasopressor_state"]
    ba_bp = report["critical_bias_audit"]["blood_pressure_regime_valid_map_ge_35"]
    assert ba_v["vaso_active_true"]["raw_windows"] > 0
    assert ba_v["vaso_active_false"]["raw_windows"] > 0
    assert ba_bp["hypotensive_map_35_to_65"]["raw_windows"] > 0
    assert ba_bp["hypotensive_map_35_to_65"]["pass_rate_pct"] > 90.0

    # Verify saved processed shards have strictly (21, 2, 1250) waveforms and 100% finite features
    for kept_cid in (100, 110):
        with np.load(processed_dir / f"case_{kept_cid}.npz", allow_pickle=False) as z:
            assert z["waveforms"].shape == (21, 2, 1250)
            assert z["waveforms"].dtype == np.float32
            assert z["targets"].shape == (21, 6)
            assert np.all(np.isfinite(z["features"]))
            meta = json.loads(str(z["metadata_json"].item()))
            assert meta["caseid"] == kept_cid
            assert meta["fold"] in {0, 1, 2, 3, 4}
