"""Offline unit tests for Phase 1 (VitalDB metadata audit & pilot caching).

Runs completely offline inside the sandbox using synthetic 500 Hz waveforms,
synthetic 1 Hz drug/NIBP tracks, and synthetic cases/trks metadata tables.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vitaldb_utils import (
    align_lowrate_to_waveform_grid,
    align_waveform_and_lowrate,
    build_time_axes,
    check_active_infusion,
    compute_1hz_art_map,
    detect_vasopressor_bolus_columns,
    discover_tracks,
    downsample_waveform_nan_safe,
    ffill_short_gaps,
    find_clean_window,
    has_min_valid_waveform_duration,
    load_config,
    load_pilot_shard,
    load_vitaldb_case_synchronized,
    plot_pilot_case_diagnostics,
    save_pilot_shard,
    select_pilot_cohort,
    select_rate_evaluation_tracks,
    summarize_pilot_case,
    unpack_vitaldb_to_numpy,
)


def _fft_amplitude_at_freq(x: np.ndarray, fs: float, target_hz: float) -> float:
    """Estimate single-sided sine amplitude at target_hz using a Hann-windowed rFFT."""
    n = len(x)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft((x - np.mean(x)) * win))
    # Normalize for Hann window coherent gain (mean(win) ~= 0.5) and single-sided spectrum (*2)
    amp_spec = (2.0 * spec) / np.sum(win)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    idx = int(np.argmin(np.abs(freqs - target_hz)))
    return float(amp_spec[idx])


# ---------------------------------------------------------------------------
# (a) Anti-aliased downsampling (500 Hz -> 125 Hz)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["butter_sosfiltfilt", "resample_poly"])
def test_antialiased_downsampling_attenuates_100hz_no_aliasing(method: str) -> None:
    """100 Hz component must be attenuated rather than aliasing into 25 Hz at 125 Hz."""
    fs_in = 500
    fs_out = 125
    duration_sec = 20
    t_500 = np.arange(duration_sec * fs_in, dtype=np.float64) / fs_in

    sig_2hz = np.sin(2.0 * np.pi * 2.0 * t_500)
    noise_100hz = np.sin(2.0 * np.pi * 100.0 * t_500)
    x_500 = sig_2hz + noise_100hz

    # Sanity check: naive subsampling aliases 100 Hz directly to |100 - 125| = 25 Hz at amplitude ~1.0
    naive_125 = x_500[::4]
    naive_alias_25hz = _fft_amplitude_at_freq(naive_125, fs=fs_out, target_hz=25.0)
    assert naive_alias_25hz > 0.95, "Expected naive subsampling to alias 100 Hz to 25 Hz."

    # Anti-aliased downsampling must keep 2 Hz intact and crush the 25 Hz alias
    y_125 = downsample_waveform_nan_safe(
        x_500,
        fs_in=fs_in,
        fs_out=fs_out,
        method=method,
        butter_order=8,
        butter_cutoff_hz=50.0,
    )
    assert y_125.dtype == np.float32
    assert len(y_125) == duration_sec * fs_out
    assert np.all(np.isfinite(y_125))

    amp_2hz = _fft_amplitude_at_freq(y_125, fs=fs_out, target_hz=2.0)
    amp_25hz_alias = _fft_amplitude_at_freq(y_125, fs=fs_out, target_hz=25.0)

    assert abs(amp_2hz - 1.0) < 0.02, f"2 Hz passband amplitude distorted: {amp_2hz}"
    # > 50 dB suppression (ratio < 0.00316)
    suppression_db = 20.0 * np.log10(max(amp_25hz_alias, 1e-12) / amp_2hz)
    assert suppression_db < -50.0, (
        f"Expected >50 dB attenuation of 100 Hz alias at 25 Hz, got {suppression_db:.1f} dB "
        f"(amp_25hz={amp_25hz_alias:.6f})"
    )

    # Verify zero phase shift against reference 2 Hz sine at 125 Hz (interior away from edges)
    t_125 = np.arange(duration_sec * fs_out, dtype=np.float64) / fs_out
    ref_2hz = np.sin(2.0 * np.pi * 2.0 * t_125)
    interior = slice(2 * fs_out, (duration_sec - 2) * fs_out)
    corr = float(np.corrcoef(y_125[interior], ref_2hz[interior])[0, 1])
    max_err = float(np.max(np.abs(y_125[interior] - ref_2hz[interior])))
    assert corr > 0.9999
    assert max_err < 0.01


# ---------------------------------------------------------------------------
# (b) NaN gap isolation & absence of bleed / ringing artifacts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["butter_sosfiltfilt", "resample_poly"])
def test_nan_gaps_do_not_bleed_or_ring_across_valid_segments(method: str) -> None:
    """NaN gaps (including non-multiple-of-4 boundaries) stay isolated with no DC step ringing."""
    fs_in = 500
    fs_out = 125
    q = fs_in // fs_out
    duration_sec = 24
    n_in = duration_sec * fs_in
    t_500 = np.arange(n_in, dtype=np.float64) / fs_in
    t_125 = np.arange(duration_sec * fs_out, dtype=np.float64) / fs_out

    # Arterial-like signal with large DC offset (90 mmHg) + 1.5 Hz pulse
    clean_500 = 90.0 + 25.0 * np.sin(2.0 * np.pi * 1.5 * t_500)
    clean_125 = 90.0 + 25.0 * np.sin(2.0 * np.pi * 1.5 * t_125)

    # Inject leading, interior (off-grid), short, and trailing NaN gaps
    gaps = [
        (0, 13),            # leading gap ending at non-multiple-of-4
        (2503, 3507),       # ~2s interior gap with non-multiple-of-4 start & end
        (6001, 6009),       # short 16ms gap
        (8500, 9500),       # 2s exact-grid gap
        (n_in - 19, n_in),  # trailing gap
    ]

    # Part 1: Clean 1.5 Hz + 90 mmHg DC signal with NaN gaps -> prove ZERO DC-step ringing
    x_clean_gapped = clean_500.copy()
    for g0, g1 in gaps:
        x_clean_gapped[g0:g1] = np.nan

    y_clean = downsample_waveform_nan_safe(
        x_clean_gapped,
        fs_in=fs_in,
        fs_out=fs_out,
        method=method,
        butter_order=8,
        butter_cutoff_hz=50.0,
    )

    expected_finite = np.isfinite(x_clean_gapped[::q])
    actual_finite = np.isfinite(y_clean)
    assert np.array_equal(actual_finite, expected_finite), (
        "NaN mask mismatch: NaNs bled into valid segments or failed to remain NaN in gaps."
    )

    # Even right at gap boundaries, DC-step ringing is completely absent (< 0.1–0.25 mmHg vs >30 mmHg for zero-fill)
    clean_err = np.abs(y_clean[actual_finite] - clean_125[actual_finite])
    edge_tol = 0.1 if method == "butter_sosfiltfilt" else 0.25
    assert float(np.max(clean_err)) < edge_tol, (
        f"Unexpected DC-step boundary ringing: max_err={np.max(clean_err):.4f}"
    )

    # Sanity check: confirm naive zero-filling before filtering WOULD cause severe (>30 mmHg) ringing
    x_zerofilled = np.where(np.isfinite(x_clean_gapped), x_clean_gapped, 0.0)
    y_zerofilled = downsample_waveform_nan_safe(
        x_zerofilled,
        fs_in=fs_in,
        fs_out=fs_out,
        method=method,
        butter_order=8,
        butter_cutoff_hz=50.0,
    )
    zerofill_ringing = float(np.max(np.abs(y_zerofilled[actual_finite] - clean_125[actual_finite])))
    assert zerofill_ringing > 30.0

    # Part 2: Add 100 Hz high-frequency noise on top of NaN-gapped signal ->
    # NaNs still never bleed and valid segment interiors (>0.1s from gap edge) stay clean
    x_noisy_gapped = clean_500 + 8.0 * np.sin(2.0 * np.pi * 100.0 * t_500)
    for g0, g1 in gaps:
        x_noisy_gapped[g0:g1] = np.nan

    y_noisy = downsample_waveform_nan_safe(
        x_noisy_gapped,
        fs_in=fs_in,
        fs_out=fs_out,
        method=method,
        butter_order=8,
        butter_cutoff_hz=50.0,
    )
    assert np.array_equal(np.isfinite(y_noisy), expected_finite)

    # Interior mask: valid samples at least 15 samples (0.12s) away from any NaN gap
    guard = 15
    interior_mask = expected_finite.copy()
    nan_indices = np.flatnonzero(~expected_finite)
    for idx in nan_indices:
        interior_mask[max(0, idx - guard) : min(len(interior_mask), idx + guard + 1)] = False
    interior_mask[:guard] = False
    interior_mask[-guard:] = False

    interior_err = np.abs(y_noisy[interior_mask] - clean_125[interior_mask])
    assert float(np.median(interior_err)) < 0.02
    assert float(np.max(interior_err)) < 0.15, (
        f"High-frequency noise or ringing leaked into valid segment interior: {np.max(interior_err):.4f}"
    )


def test_downsample_edge_cases_empty_and_all_nan() -> None:
    empty = downsample_waveform_nan_safe(np.array([], dtype=np.float64), fs_in=500, fs_out=125)
    assert empty.size == 0
    assert empty.dtype == np.float32

    all_nan = downsample_waveform_nan_safe(np.full(1000, np.nan), fs_in=500, fs_out=125)
    assert all_nan.shape == (250,)
    assert np.all(np.isnan(all_nan))


# ---------------------------------------------------------------------------
# (c) Exact timestamp alignment between 125 Hz waveforms & 1 Hz drug/NIBP
# ---------------------------------------------------------------------------


def test_waveform_125hz_and_lowrate_1hz_exact_alignment_and_shard_roundtrip(tmp_path: Path) -> None:
    """125 Hz waveform timestamps align identically with 1 Hz drug/NIBP arrays and survive .npz I/O."""
    fs_in = 500
    fs_out = 125
    lowrate_fs = 1

    # Deliberately give 500 Hz waveforms an extra 0.6s trailing fraction vs 30s 1 Hz tracks
    n_wf_500 = 30 * fs_in + 300
    t_500 = np.arange(n_wf_500, dtype=np.float64) / fs_in

    # Place smooth Gaussian pulses centered at exact integer seconds t = 5, 12, 25 s
    event_seconds = [5, 12, 25]
    art_500 = np.full(n_wf_500, 70.0, dtype=np.float64)
    for t_ev in event_seconds:
        art_500 += 40.0 * np.exp(-0.5 * ((t_500 - t_ev) / 0.12) ** 2)
    ecg_500 = np.sin(2.0 * np.pi * 1.2 * t_500)
    pleth_500 = np.cos(2.0 * np.pi * 1.2 * t_500)

    # 1 Hz drug infusion starts at t = 12s; NIBP readings at t = 5s and t = 25s
    drug_1hz = np.zeros(30, dtype=np.float64)
    drug_1hz[12:] = 5.0
    nibp_1hz = np.full(30, np.nan, dtype=np.float64)
    nibp_1hz[5] = 105.0
    nibp_1hz[25] = 110.0

    wf_125, lr_1hz, duration_sec = align_waveform_and_lowrate(
        waveforms_highrate={"ecg": ecg_500, "pleth": pleth_500, "art": art_500},
        lowrate_tracks={"Orchestra/NEPI_RATE": drug_1hz, "Solar8000/NIBP_MBP": nibp_1hz},
        fs_in=fs_in,
        fs_out=fs_out,
        lowrate_fs=lowrate_fs,
    )

    assert duration_sec == 30
    t_125, t_1 = build_time_axes(duration_sec, fs_out=fs_out, lowrate_fs=lowrate_fs)
    assert len(wf_125["art"]) == duration_sec * fs_out
    assert len(lr_1hz["Orchestra/NEPI_RATE"]) == duration_sec * lowrate_fs
    assert np.array_equal(t_125[::fs_out], t_1)

    # Every Gaussian peak in downsampled 125 Hz ART must land at exact sample index t_ev * 125
    for t_ev in event_seconds:
        win = slice((t_ev - 1) * fs_out, (t_ev + 1) * fs_out)
        peak_idx = (t_ev - 1) * fs_out + int(np.argmax(wf_125["art"][win]))
        assert peak_idx == t_ev * fs_out, (
            f"Peak shifted: expected index {t_ev * fs_out} (t={t_ev}s), got {peak_idx} "
            f"(t={t_125[peak_idx]}s)"
        )
        assert t_125[peak_idx] == t_1[t_ev]

    # Verify exact alignment of 1 Hz drug step at t = 12s
    assert lr_1hz["Orchestra/NEPI_RATE"][11] == 0.0
    assert lr_1hz["Orchestra/NEPI_RATE"][12] == 5.0

    # Round-trip save & load compressed .npz shard
    shard_path = tmp_path / "case_9999.npz"
    meta = {
        "caseid": 9999,
        "subjectid": 4242,
        "weight": 72.5,
        "age": 61.0,
        "sex": "M",
        "department": "General surgery",
        "optype": "Hepatic",
        "cohort_group": "vasopressor",
    }
    save_pilot_shard(
        output_path=shard_path,
        ecg=wf_125["ecg"],
        pleth=wf_125["pleth"],
        art=wf_125["art"],
        drugs_1hz={"Orchestra/NEPI_RATE": lr_1hz["Orchestra/NEPI_RATE"]},
        nibp_1hz={"Solar8000/NIBP_MBP": lr_1hz["Solar8000/NIBP_MBP"]},
        metadata=meta,
    )

    loaded = load_pilot_shard(shard_path)
    assert loaded["ecg"].dtype == np.float32
    assert loaded["duration_sec"] == 30
    assert np.allclose(loaded["art"], wf_125["art"], equal_nan=True)
    assert loaded["drug_track_names"] == ["Orchestra/NEPI_RATE"]
    assert loaded["nibp_track_names"] == ["Solar8000/NIBP_MBP"]
    assert loaded["metadata"]["caseid"] == 9999
    assert loaded["metadata"]["subjectid"] == 4242
    assert loaded["metadata"]["weight"] == pytest.approx(72.5)

    # Verify summary & diagnostic plot generation offline
    art_map = compute_1hz_art_map(loaded["art"], fs_out=125)
    assert art_map.shape == (30,)
    summary = summarize_pilot_case(
        ecg=loaded["ecg"],
        pleth=loaded["pleth"],
        art=loaded["art"],
        drugs_1hz=loaded["drugs"],
        nibp_1hz=loaded["nibp"],
        metadata=loaded["metadata"],
    )
    assert summary["duration_sec"] == 30
    assert summary["drugs"]["Orchestra/NEPI_RATE"]["active_seconds_gt0"] == 18

    png_path = plot_pilot_case_diagnostics(
        shard=loaded,
        output_path=tmp_path / "case_9999_vasopressor.png",
        vasopressor_track_names=["Orchestra/NEPI_RATE"],
        zoom_window_sec=10,
    )
    assert png_path.exists() and png_path.stat().st_size > 1000


# ---------------------------------------------------------------------------
# (d) Pilot cohort selection: strict subjectid uniqueness & active-infusion check
# ---------------------------------------------------------------------------


def test_check_active_infusion_prefers_rate_and_enforces_5min_threshold() -> None:
    """Active check must require >= 300s > 0 and prefer RATE tracks over cumulative VOL tracks."""
    # Case with a 60s bolus where cumulative VOL stays > 0 for 600s, while RATE is > 0 only 60s
    rate_short = np.zeros(600, dtype=np.float32)
    rate_short[:60] = 2.0
    vol_cumul = np.ones(600, dtype=np.float32) * 1.5

    ok_short, info_short = check_active_infusion(
        {"Orchestra/NEPI_RATE": rate_short, "Orchestra/NEPI_VOL": vol_cumul},
        min_active_seconds=300,
    )
    assert not ok_short
    assert info_short["evaluated_tracks"] == ["Orchestra/NEPI_RATE"]
    assert info_short["max_track_active_seconds"] == 60

    # Case with 360s active infusion (> 5 min) passes
    rate_long = np.zeros(600, dtype=np.float32)
    rate_long[100:460] = 4.5
    ok_long, info_long = check_active_infusion(
        {"Orchestra/NEPI_RATE": rate_long, "Orchestra/NEPI_VOL": vol_cumul},
        min_active_seconds=300,
    )
    assert ok_long
    assert info_long["max_track_active_seconds"] == 360


def test_pilot_case_selection_enforces_strict_unique_subjectids_and_determinism() -> None:
    """Selection must yield 20 distinct subjectids across 10 vaso + 10 control deterministically."""
    core_tracks = ["SNUADC/ECG_II", "SNUADC/PLETH", "SNUADC/ART"]

    case_rows = []
    trk_rows = []
    active_caseids: set[int] = set()

    # 1. Create 14 distinct vasopressor subjects, each with 2 duplicate-subjectid cases
    #    (and make 2 subjects inactive so verify_vaso_fn rejects them!)
    cid = 1
    for subj in range(100, 114):
        for dup in range(2):
            case_rows.append(
                {
                    "caseid": cid,
                    "subjectid": subj,
                    "weight": 70.0,
                    "age": 55.0,
                    "sex": "M",
                    "department": "General surgery",
                    "optype": "Hepatic",
                }
            )
            for t in core_tracks:
                trk_rows.append({"caseid": cid, "tname": t})
            t_drug = "Orchestra/NEPI_RATE" if subj % 2 == 0 else "Orchestra/PHEN_RATE"
            trk_rows.append({"caseid": cid, "tname": t_drug})
            if subj >= 102:  # subjects 100 and 101 have empty/inactive drug tracks
                active_caseids.add(cid)
            cid += 1

    # 2. Give some of the SAME vasopressor subjects (102..107) a separate control surgery
    #    to prove cross-arm subjectid deduplication works!
    for subj in range(102, 108):
        case_rows.append(
            {
                "caseid": cid,
                "subjectid": subj,
                "weight": 70.0,
                "age": 55.0,
                "sex": "M",
                "department": "General surgery",
                "optype": "Colorectal",
            }
        )
        for t in core_tracks:
            trk_rows.append({"caseid": cid, "tname": t})
        cid += 1

    # 3. Create 4 cases with NON-pilot vasopressor (EPI) -> MUST be excluded from controls!
    for subj in range(200, 204):
        case_rows.append(
            {
                "caseid": cid,
                "subjectid": subj,
                "weight": 65.0,
                "age": 60.0,
                "sex": "F",
                "department": "Thoracic surgery",
                "optype": "Lung",
            }
        )
        for t in core_tracks:
            trk_rows.append({"caseid": cid, "tname": t})
        trk_rows.append({"caseid": cid, "tname": "Orchestra/EPI_RATE"})
        cid += 1

    # 4. Create 14 distinct true control subjects, each with 2 duplicate-subjectid cases
    #    (some with anaesthetic-only PPF pump track, which is allowed in control arm)
    for subj in range(300, 314):
        for dup in range(2):
            case_rows.append(
                {
                    "caseid": cid,
                    "subjectid": subj,
                    "weight": 68.0,
                    "age": 48.0,
                    "sex": "F",
                    "department": "Gynecology",
                    "optype": "Others",
                }
            )
            for t in core_tracks:
                trk_rows.append({"caseid": cid, "tname": t})
            if dup == 0:
                trk_rows.append({"caseid": cid, "tname": "Orchestra/PPF20_RATE"})
            cid += 1

    cases_df = pd.DataFrame(case_rows)
    trks_df = pd.DataFrame(trk_rows)

    config = load_config(REPO_ROOT / "configs" / "phase1.yaml")
    discovered = discover_tracks(trks_df, config)

    def mock_verify_vaso(caseid: int, tracks: list[str]) -> tuple[bool, dict]:
        return (caseid in active_caseids), {"tracks": tracks}

    sel1 = select_pilot_cohort(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_tracks,
        pilot_vaso_tracks=discovered["pilot_vasopressor_tracks"],
        all_vaso_tracks=discovered["vasopressor_tracks"],
        n_vaso=10,
        n_control=10,
        seed=42,
        verify_vaso_fn=mock_verify_vaso,
    )
    sel2 = select_pilot_cohort(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_tracks,
        pilot_vaso_tracks=discovered["pilot_vasopressor_tracks"],
        all_vaso_tracks=discovered["vasopressor_tracks"],
        n_vaso=10,
        n_control=10,
        seed=42,
        verify_vaso_fn=mock_verify_vaso,
    )

    # Exact counts & determinism
    assert len(sel1) == 20
    assert [x["caseid"] for x in sel1] == [x["caseid"] for x in sel2]

    vaso_sel = [x for x in sel1 if x["cohort_group"] == "vasopressor"]
    ctrl_sel = [x for x in sel1 if x["cohort_group"] == "control"]
    assert len(vaso_sel) == 10
    assert len(ctrl_sel) == 10

    # Strictly 20 unique subjectids across both arms
    all_sids = [x["subjectid"] for x in sel1]
    assert len(set(all_sids)) == 20

    # All vasopressor cases passed active verification
    assert all(x["caseid"] in active_caseids for x in vaso_sel)

    # No control case may belong to EPI subjects (200..203) or overlap vasopressor subjects
    vaso_sids = {x["subjectid"] for x in vaso_sel}
    ctrl_sids = {x["subjectid"] for x in ctrl_sel}
    assert vaso_sids.isdisjoint(ctrl_sids)
    assert all(sid >= 300 for sid in ctrl_sids)


# ---------------------------------------------------------------------------
# (e) Offline metadata audit script logic check
# ---------------------------------------------------------------------------


def test_audit_script_computes_exact_counts_offline() -> None:
    """Verify scripts/01_audit_vitaldb.py run_audit_from_dataframes on synthetic metadata."""
    spec = importlib.util.spec_from_file_location(
        "audit_mod", REPO_ROOT / "scripts" / "01_audit_vitaldb.py"
    )
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_mod)

    config = load_config(REPO_ROOT / "configs" / "phase1.yaml")

    cases_df = pd.DataFrame(
        [
            {"caseid": 1, "subjectid": 10, "department": "General surgery", "optype": "Hepatic"},
            {"caseid": 2, "subjectid": 10, "department": "General surgery", "optype": "Biliary"},
            {"caseid": 3, "subjectid": 20, "department": "Thoracic surgery", "optype": "Lung"},
            {"caseid": 4, "subjectid": 30, "department": "Gynecology", "optype": "Others"},
        ]
    )
    trks_df = pd.DataFrame(
        [
            # Case 1: all 3 core + NIBP + NEPI
            {"caseid": 1, "tname": "SNUADC/ECG_II"},
            {"caseid": 1, "tname": "SNUADC/PLETH"},
            {"caseid": 1, "tname": "SNUADC/ART"},
            {"caseid": 1, "tname": "Solar8000/NIBP_MBP"},
            {"caseid": 1, "tname": "Orchestra/NEPI_RATE"},
            # Case 2 (same subject 10): all 3 core + PHEN
            {"caseid": 2, "tname": "SNUADC/ECG_II"},
            {"caseid": 2, "tname": "SNUADC/PLETH"},
            {"caseid": 2, "tname": "SNUADC/ART"},
            {"caseid": 2, "tname": "Orchestra/PHEN_RATE"},
            # Case 3: all 3 core + PPF only (control)
            {"caseid": 3, "tname": "SNUADC/ECG_II"},
            {"caseid": 3, "tname": "SNUADC/PLETH"},
            {"caseid": 3, "tname": "SNUADC/ART"},
            {"caseid": 3, "tname": "Orchestra/PPF20_RATE"},
            # Case 4: missing ART (excluded from core cohort) + NEPI
            {"caseid": 4, "tname": "SNUADC/ECG_II"},
            {"caseid": 4, "tname": "SNUADC/PLETH"},
            {"caseid": 4, "tname": "Orchestra/NEPI_RATE"},
        ]
    )

    summary = audit_mod.run_audit_from_dataframes(cases_df, trks_df, config)
    core = summary["core_waveform_cohort"]
    assert core["total_cases"] == 3
    assert core["unique_subjectids"] == 2
    assert core["with_any_nibp_cases"] == 1
    assert core["with_any_vasopressor_cases"] == 2
    assert core["control_no_vasopressor_cases"] == 1

    dists = summary["vasopressor_positive_distributions"]["core_waveform_cohort"]
    assert dists["department"] == {"General surgery": 2}
    assert dists["optype"] == {"Hepatic": 1, "Biliary": 1}


# ---------------------------------------------------------------------------
# Phase 1 Audit Fixes (Bugs 1–5)
# ---------------------------------------------------------------------------


def test_fix1_timestamp_anchored_alignment_never_truncates_and_handles_1d_squeeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offset/shorter low-rate timestamps map onto waveform t0 without truncating waveforms."""
    fs_in = 500
    duration_sec = 60
    t0 = 1000.0

    # Unpack helper handles both 2D [ts, vals...] and tuple (1D squeezed vals, ts)
    raw_2d = np.column_stack([np.array([1010.0, 1011.0]), np.array([3.5, 4.0])])
    vals_2d, ts_2d = unpack_vitaldb_to_numpy(raw_2d, n_tracks=1, with_timestamp=True)
    assert vals_2d.shape == (2, 1)
    assert np.array_equal(ts_2d, np.array([1010.0, 1011.0]))

    raw_tuple_1d = (np.array([3.5, 4.0]), np.array([1010.0, 1011.0]))
    vals_t, ts_t = unpack_vitaldb_to_numpy(raw_tuple_1d, n_tracks=1, with_timestamp=True)
    assert vals_t.shape == (2, 1)
    assert np.array_equal(ts_t, np.array([1010.0, 1011.0]))

    # Offset, shorter drug track: only covers t = 1015.2 .. 1034.8 (20s vs 60s waveforms)
    lr_ts = np.arange(1015.0, 1035.0, 1.0) + 0.2
    lr_vals = np.linspace(1.0, 20.0, 20)
    lr_vals[5] = np.nan  # interior NaN stays NaN

    wf_500 = {
        "ecg": np.zeros(duration_sec * fs_in, dtype=np.float64),
        "pleth": np.zeros(duration_sec * fs_in, dtype=np.float64),
        "art": np.full(duration_sec * fs_in, 80.0, dtype=np.float64),
    }
    wf_125, lr_1hz, out_dur = align_waveform_and_lowrate(
        waveforms_highrate=wf_500,
        lowrate_tracks={"Orchestra/NEPI_RATE": lr_vals},
        fs_in=fs_in,
        fs_out=125,
        lowrate_fs=1,
        wf_t0=t0,
        lowrate_timestamps=lr_ts,
    )

    assert out_dur == 60, "Core waveforms must NEVER be truncated to shorter 20s low-rate track."
    assert len(wf_125["art"]) == 60 * 125
    nepi = lr_1hz["Orchestra/NEPI_RATE"]
    assert len(nepi) == 60
    assert np.all(np.isnan(nepi[:15]))
    assert np.all(np.isnan(nepi[35:]))
    assert np.isnan(nepi[20])  # lr_vals[5] was NaN at index 15 + 5 = 20
    assert nepi[15] == pytest.approx(1.0)
    assert nepi[34] == pytest.approx(20.0)

    # Also test load_vitaldb_case_synchronized end-to-end with mocked 1-track tuple squeeze
    class _FakeVitalFile:
        def __init__(self, caseid: int, track_names: list[str]) -> None:
            self.caseid = caseid
            self.track_names = track_names

        def to_numpy(self, track_names: list[str], interval: float, return_timestamp: bool = False):
            if len(track_names) == 3:
                n = duration_sec * fs_in
                ts = t0 + np.arange(n, dtype=np.float64) / fs_in
                vals = np.column_stack([np.ones(n), np.ones(n) * 2.0, np.ones(n) * 85.0])
                return (vals, ts) if return_timestamp else vals
            # Single low-rate track returned as squeezed 1D values in tuple (vals, ts)
            ts = t0 + np.array([12.1, 14.0, 25.0])
            vals_1d = np.array([2.5, 3.0, 4.5])
            return (vals_1d, ts) if return_timestamp else vals_1d

    fake_mod = types.ModuleType("vitaldb")
    fake_mod.VitalFile = _FakeVitalFile  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vitaldb", fake_mod)

    wf_out, drugs_out, nibp_out = load_vitaldb_case_synchronized(
        caseid=101,
        core_tracks={"ecg": "SNUADC/ECG_II", "pleth": "SNUADC/PLETH", "art": "SNUADC/ART"},
        drug_tracks=["Orchestra/NEPI_RATE"],
        nibp_tracks=[],
        fs_in=500,
        lowrate_fs=1,
    )
    assert len(wf_out["art"]) == duration_sec * fs_in
    assert nibp_out == {}
    arr_nepi = drugs_out["Orchestra/NEPI_RATE"]
    assert len(arr_nepi) == duration_sec
    assert arr_nepi[12] == pytest.approx(2.5)
    assert np.isnan(arr_nepi[13])
    assert arr_nepi[14] == pytest.approx(3.0)
    assert arr_nepi[25] == pytest.approx(4.5)
    assert np.all(np.isnan(arr_nepi[:12]))
    assert np.all(np.isnan(arr_nepi[26:]))


def test_fix2_strict_rate_gating_rejects_vol_and_conc_without_fallback() -> None:
    """select_rate_evaluation_tracks must reject _VOL/_CONC and never fall back when no RATE exists."""
    assert select_rate_evaluation_tracks(["Orchestra/NEPI_VOL", "Orchestra/NEPI_CONC"]) == []
    assert select_rate_evaluation_tracks(
        [
            "Orchestra/NEPI_VOL",
            "Orchestra/NEPI_CONC",
            "Orchestra/NEPI_RATE_VOL",
            "Orchestra/NEPI_RATE_CONC",
            "Orchestra/NEPI_RATE",
        ]
    ) == ["Orchestra/NEPI_RATE"]

    ok, info = check_active_infusion(
        {
            "Orchestra/NEPI_VOL": np.ones(600, dtype=np.float32),
            "Orchestra/NEPI_CONC": np.ones(600, dtype=np.float32),
        },
        min_active_seconds=300,
    )
    assert not ok
    assert info["evaluated_tracks"] == []
    assert info["max_track_active_seconds"] == 0


def test_fix3_sparse_05hz_pump_ffill_short_gaps_preserves_raw_shard(tmp_path: Path) -> None:
    """0.5 Hz alternating-NaN pump rates pass >= 5 min via ffill<=10s while raw shards stay unfilled."""
    # Verify ffill_short_gaps boundary behavior: leading NaNs stay NaN; <=10s filled; >10s stay NaN
    arr = np.full(40, np.nan, dtype=np.float64)
    arr[2] = 5.0   # followed by 10 NaNs at [3..12] -> SHOULD be filled
    arr[13] = 7.0  # followed by 11 NaNs at [14..24] -> MUST remain NaN (> 10)
    arr[25] = 3.0
    filled = ffill_short_gaps(arr, max_gap_sec=10)
    assert np.all(np.isnan(filled[:2]))
    assert np.all(filled[2:13] == 5.0)
    assert filled[13] == 7.0
    assert np.all(np.isnan(filled[14:25]))
    assert filled[25] == 3.0

    # 0.5 Hz pump rate: value 4.0 every 2 seconds over [100, 458] (180 raw finite samples, 179 interior 1s NaNs;
    # indices 459..599 are a 141s > 10s trailing NaN silence and stay NaN)
    rate_05hz = np.full(600, np.nan, dtype=np.float32)
    rate_05hz[100:460:2] = 4.0
    assert int(np.sum(np.isfinite(rate_05hz) & (rate_05hz > 0))) == 180  # raw count < 300

    ok, info = check_active_infusion(
        {"Orchestra/NEPI_RATE": rate_05hz},
        min_active_seconds=300,
        max_gap_sec=10,
    )
    assert ok, "0.5 Hz pump updating over 359s must pass 300s active check after <=10s ffill."
    assert info["max_track_active_seconds"] == 359
    assert info["per_track"]["Orchestra/NEPI_RATE"]["raw_nonzero_samples"] == 180

    # Raw array saved into .npz must remain unfilled; diagnostic plot still renders cleanly
    n_wf = 600 * 125
    t_125 = np.arange(n_wf, dtype=np.float64) / 125.0
    shard_path = tmp_path / "case_5555.npz"
    save_pilot_shard(
        output_path=shard_path,
        ecg=np.sin(2.0 * np.pi * 1.2 * t_125),
        pleth=np.sin(2.0 * np.pi * 1.2 * t_125),
        art=85.0 + 20.0 * np.sin(2.0 * np.pi * 1.2 * t_125),
        drugs_1hz={"Orchestra/NEPI_RATE": rate_05hz},
        nibp_1hz={},
        metadata={"caseid": 5555, "subjectid": 8888, "cohort_group": "vasopressor"},
    )
    loaded = load_pilot_shard(shard_path)
    assert np.array_equal(np.isnan(loaded["drugs"]["Orchestra/NEPI_RATE"]), np.isnan(rate_05hz))

    png = plot_pilot_case_diagnostics(
        shard=loaded,
        output_path=tmp_path / "case_5555_vaso.png",
        vasopressor_track_names=["Orchestra/NEPI_RATE"],
        zoom_window_sec=30,
    )
    assert png.exists() and png.stat().st_size > 1000


def test_fix4_bolus_free_control_exclusion_and_metadata_logging(tmp_path: Path) -> None:
    """Cases with > 0 in detected intraop vasopressor bolus columns are excluded from controls."""
    core_tracks = ["SNUADC/ECG_II", "SNUADC/PLETH", "SNUADC/ART"]

    case_rows = []
    trk_rows = []
    # 2 vasopressor infusion cases
    for cid, subj in [(1, 1001), (2, 1002)]:
        case_rows.append(
            {
                "caseid": cid,
                "subjectid": subj,
                "intraop_phe": 100.0 if cid == 1 else 0.0,
                "intraop_eph": 0.0,
                "intraop_epi": np.nan,
                "intraop_ebl": 300.0,
                "intraop_ppf": 120.0,
            }
        )
        for t in core_tracks + ["Orchestra/NEPI_RATE"]:
            trk_rows.append({"caseid": cid, "tname": t})

    # 3 bolus-positive non-infusion cases -> MUST be excluded from control pool
    bolus_contaminated = [
        (3, 2001, 50.0, 0.0, 0.0),   # intraop_phe > 0
        (4, 2002, 0.0, 10.0, 0.0),   # intraop_eph > 0
        (5, 2003, 0.0, 0.0, 5.0),    # intraop_epi > 0
    ]
    for cid, subj, phe, eph, epi in bolus_contaminated:
        case_rows.append(
            {
                "caseid": cid,
                "subjectid": subj,
                "intraop_phe": phe,
                "intraop_eph": eph,
                "intraop_epi": epi,
                "intraop_ebl": 200.0,
                "intraop_ppf": 100.0,
            }
        )
        for t in core_tracks:
            trk_rows.append({"caseid": cid, "tname": t})

    # 3 clean bolus-free control cases (0 or NaN across all vasopressor bolus cols)
    for cid, subj in [(6, 3001), (7, 3002), (8, 3003)]:
        case_rows.append(
            {
                "caseid": cid,
                "subjectid": subj,
                "intraop_phe": 0.0,
                "intraop_eph": np.nan,
                "intraop_epi": 0.0,
                "intraop_ebl": 250.0,
                "intraop_ppf": 150.0,
            }
        )
        for t in core_tracks:
            trk_rows.append({"caseid": cid, "tname": t})

    cases_df = pd.DataFrame(case_rows)
    trks_df = pd.DataFrame(trk_rows)

    detected_bolus = detect_vasopressor_bolus_columns(cases_df)
    assert detected_bolus == ["intraop_eph", "intraop_epi", "intraop_phe"]

    selected = select_pilot_cohort(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_tracks,
        pilot_vaso_tracks=["Orchestra/NEPI_RATE"],
        all_vaso_tracks=["Orchestra/NEPI_RATE"],
        n_vaso=2,
        n_control=2,
        seed=42,
    )
    ctrl_cids = {item["caseid"] for item in selected if item["cohort_group"] == "control"}
    assert ctrl_cids.issubset({6, 7, 8}), f"Bolus-contaminated case entered controls: {ctrl_cids}"

    # Verify bolus metadata persists through shard save/load and per-case report summary
    vaso_item = next(item for item in selected if item["caseid"] == 1)
    assert vaso_item["intraop_vasopressor_boluses"]["intraop_phe"] == 100.0
    assert vaso_item["intraop_vasopressor_boluses"]["intraop_epi"] is None

    shard_path = tmp_path / "case_1.npz"
    save_pilot_shard(
        output_path=shard_path,
        ecg=np.zeros(125 * 10, dtype=np.float32),
        pleth=np.zeros(125 * 10, dtype=np.float32),
        art=np.full(125 * 10, 80.0, dtype=np.float32),
        drugs_1hz={},
        nibp_1hz={},
        metadata={
            "caseid": 1,
            "subjectid": 1001,
            "cohort_group": "vasopressor",
            "intraop_vasopressor_boluses": vaso_item["intraop_vasopressor_boluses"],
        },
    )
    loaded = load_pilot_shard(shard_path)
    assert loaded["metadata"]["intraop_vasopressor_boluses"]["intraop_phe"] == 100.0
    summary = summarize_pilot_case(
        ecg=loaded["ecg"],
        pleth=loaded["pleth"],
        art=loaded["art"],
        drugs_1hz=loaded["drugs"],
        nibp_1hz=loaded["nibp"],
        metadata=loaded["metadata"],
    )
    assert summary["intraop_vasopressor_boluses"]["intraop_phe"] == 100.0


def test_fix5_subjectid_float_serialization_art_pulsatility_and_fallback(tmp_path: Path) -> None:
    """Fix 5: float subjectid -> int, ART pulsatility zoom selection, and candidate fallback."""
    # (1) Integer-valued float subjectid serializes cleanly as int
    shard_path = tmp_path / "case_77.npz"
    save_pilot_shard(
        output_path=shard_path,
        ecg=np.zeros(125 * 10, dtype=np.float32),
        pleth=np.zeros(125 * 10, dtype=np.float32),
        art=np.full(125 * 10, 80.0, dtype=np.float32),
        drugs_1hz={},
        nibp_1hz={},
        metadata={"caseid": 77, "subjectid": 1234.0, "cohort_group": "control"},
    )
    loaded = load_pilot_shard(shard_path)
    assert loaded["metadata"]["subjectid"] == 1234
    assert isinstance(loaded["metadata"]["subjectid"], int)

    # (2) find_clean_window requires physiological ART pulsatility (mean > 30, ptp > 15 mmHg)
    fs = 125
    t = np.arange(120 * fs, dtype=np.float64) / fs
    ecg = np.sin(2.0 * np.pi * 1.2 * t).astype(np.float32)
    pleth = np.cos(2.0 * np.pi * 1.2 * t).astype(np.float32)
    art = np.empty_like(ecg)
    # First 60s: damped/zeroed ART line (mean=10 mmHg, ptp=4 mmHg)
    art[: 60 * fs] = (10.0 + 2.0 * np.sin(2.0 * np.pi * 1.2 * t[: 60 * fs])).astype(np.float32)
    # Second 60s: physiological pulsatile ART (mean=85 mmHg, ptp=40 mmHg)
    art[60 * fs :] = (85.0 + 20.0 * np.sin(2.0 * np.pi * 1.2 * t[60 * fs :])).astype(np.float32)

    zoom_start = find_clean_window(ecg, pleth, art, fs=fs, window_sec=30)
    assert zoom_start >= 60, f"Expected zoom window in pulsatile [60, 120), got t={zoom_start}s"

    # (3) has_min_valid_waveform_duration + resilient fallback in select_pilot_cohort
    ok_short, sec_short = has_min_valid_waveform_duration(
        np.zeros(45 * fs), np.zeros(45 * fs), np.zeros(45 * fs), fs=fs, min_valid_sec=60.0
    )
    assert not ok_short and sec_short == pytest.approx(45.0)
    ok_long, sec_long = has_min_valid_waveform_duration(
        np.zeros(90 * fs), np.zeros(90 * fs), np.zeros(90 * fs), fs=fs, min_valid_sec=60.0
    )
    assert ok_long and sec_long == pytest.approx(90.0)

    # Simulate first two control candidates failing (exception / < 60s valid) and verify fallback
    core_tracks = ["SNUADC/ECG_II", "SNUADC/PLETH", "SNUADC/ART"]
    cases_df = pd.DataFrame(
        [
            {"caseid": 1, "subjectid": 10.0},
            {"caseid": 2, "subjectid": 20.0},
            {"caseid": 3, "subjectid": 30.0},
            {"caseid": 4, "subjectid": 40.0},
        ]
    )
    trks_df = pd.DataFrame(
        [{"caseid": cid, "tname": t} for cid in (1, 2, 3, 4) for t in core_tracks]
        + [{"caseid": 1, "tname": "Orchestra/NEPI_RATE"}]
    )

    attempted_controls: list[int] = []

    def flaky_control_verifier(caseid: int) -> tuple[bool, dict]:
        attempted_controls.append(caseid)
        if len(attempted_controls) <= 2:
            # First two shuffled candidates simulate download failure and <60s valid waveform
            return False, {"error": "simulated failure"}
        return True, {"valid_core_sec": 120.0}

    sel = select_pilot_cohort(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_tracks,
        pilot_vaso_tracks=["Orchestra/NEPI_RATE"],
        all_vaso_tracks=["Orchestra/NEPI_RATE"],
        n_vaso=1,
        n_control=1,
        seed=42,
        verify_control_fn=flaky_control_verifier,
    )
    assert len(attempted_controls) == 3
    ctrl = next(x for x in sel if x["cohort_group"] == "control")
    assert ctrl["caseid"] == attempted_controls[-1]
    assert isinstance(ctrl["subjectid"], int)

    # (4) Direct test of scripts/02_cache_pilot.py _download_and_cache_case try/except & <60s guard
    spec = importlib.util.spec_from_file_location(
        "cache_pilot_mod", REPO_ROOT / "scripts" / "02_cache_pilot.py"
    )
    assert spec is not None and spec.loader is not None
    cache_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cache_mod)

    core_map = {"ecg": "SNUADC/ECG_II", "pleth": "SNUADC/PLETH", "art": "SNUADC/ART"}
    # Case A: simulated download exception -> returns (False, {"error": ...}) instead of crashing
    orig_loader = cache_mod.load_vitaldb_case_synchronized
    try:
        def _boom(**kwargs):
            raise ConnectionError("simulated network error")

        cache_mod.load_vitaldb_case_synchronized = _boom
        ok_err, info_err = cache_mod._download_and_cache_case(
            caseid=901,
            cohort_group="control",
            row={"caseid": 901, "subjectid": 9001.0},
            case_drug_tracks=[],
            case_nibp_tracks=[],
            core_map=core_map,
            bolus_cols=[],
            shards_dir=tmp_path,
            fs_in=500,
            fs_out=125,
            lowrate_fs=1,
            downsample_kwargs={"method": "butter_sosfiltfilt", "butter_order": 8, "butter_cutoff_hz": 50.0},
            min_valid_core_sec=60.0,
            overwrite=True,
        )
        assert not ok_err and "simulated network error" in info_err["error"]

        # Case B: <60s of valid core waveforms -> returns (False, ...) and does not save shard
        def _short_wf(**kwargs):
            n = 30 * 500
            return (
                {"ecg": np.zeros(n), "pleth": np.zeros(n), "art": np.full(n, 80.0)},
                {},
                {},
            )

        cache_mod.load_vitaldb_case_synchronized = _short_wf
        ok_short_case, info_short_case = cache_mod._download_and_cache_case(
            caseid=902,
            cohort_group="control",
            row={"caseid": 902, "subjectid": 9002.0},
            case_drug_tracks=[],
            case_nibp_tracks=[],
            core_map=core_map,
            bolus_cols=[],
            shards_dir=tmp_path,
            fs_in=500,
            fs_out=125,
            lowrate_fs=1,
            downsample_kwargs={"method": "butter_sosfiltfilt", "butter_order": 8, "butter_cutoff_hz": 50.0},
            min_valid_core_sec=60.0,
            overwrite=True,
        )
        assert not ok_short_case and "valid_core_sec" in info_short_case["error"]
        assert not (tmp_path / "case_902.npz").exists()
    finally:
        cache_mod.load_vitaldb_case_synchronized = orig_loader
