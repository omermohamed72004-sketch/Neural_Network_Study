#!/usr/bin/env python3
"""Phase 1 — Script 02: Deterministic 20-Case Pilot Cache & Diagnostics.

Selects 20 distinct subjectids (seed=42):
  - 10 cases with active norepinephrine (NEPI) or phenylephrine (PHEN) _RATE
    infusion tracks verified > 0 for at least 5 minutes (300 seconds, with
    <=10s short-gap forward-fill for sparse ~0.5 Hz pump sampling)
  - 10 control cases with zero vasopressor tracks AND zero intraoperative
    vasopressor boluses (e.g., intraop_phe, intraop_eph, intraop_epi)

For each candidate case:
  - Loads core waveforms at native 500 Hz (interval=1/500) and matching drug &
    NIBP tracks at 1 Hz from a single shared VitalFile, anchoring low-rate
    observations by timestamp onto the core waveform timeline without ever
    truncating core waveforms to shorter drug/NIBP tracks.
  - Verifies >= 60s of valid core waveforms; on download/alignment failure or
    insufficient valid data, skips cleanly and falls back to the next
    deterministic candidate in the shuffled pool.
  - Downsamples 500 Hz -> 125 Hz using anti-aliased, NaN-safe filtering.
  - Saves compressed .npz shard in data/pilot_shards/case_{caseid}.npz
    (preserving raw unfilled 1 Hz drug arrays and bolus metadata).
  - Logs per-case stats to artifacts/pilot_cache_report.json.
  - Generates 4 diagnostic plots (2 vasopressor, 2 control) in artifacts/pilot_plots/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vitaldb_utils import (
    align_waveform_and_lowrate,
    check_active_infusion,
    detect_vasopressor_bolus_columns,
    discover_tracks,
    extract_bolus_metadata,
    get_core_waveform_caseids,
    has_min_valid_waveform_duration,
    load_config,
    load_or_fetch_metadata,
    load_pilot_shard,
    load_vitaldb_case_synchronized,
    plot_pilot_case_diagnostics,
    save_pilot_shard,
    select_pilot_cohort,
    select_rate_evaluation_tracks,
    summarize_pilot_case,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic 20-case VitalDB pilot cache with anti-aliased resampling."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "phase1.yaml"),
        help="Path to phase1.yaml configuration file.",
    )
    parser.add_argument(
        "--refresh-meta",
        action="store_true",
        help="Force redownload of cases.csv and trks.csv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download and overwrite existing pilot .npz shards.",
    )
    return parser.parse_args()


def _download_and_cache_case(
    caseid: int,
    cohort_group: str,
    row: Mapping[str, Any],
    case_drug_tracks: Sequence[str],
    case_nibp_tracks: Sequence[str],
    core_map: Mapping[str, str],
    bolus_cols: Sequence[str],
    shards_dir: Path,
    fs_in: int,
    fs_out: int,
    lowrate_fs: int,
    downsample_kwargs: Mapping[str, Any],
    min_valid_core_sec: float,
    overwrite: bool,
) -> tuple[bool, dict[str, Any]]:
    """Download, align, validate (>= min_valid_core_sec), and cache one pilot shard safely."""
    shard_path = shards_dir / f"case_{caseid}.npz"
    bolus_meta = extract_bolus_metadata(row, bolus_cols)

    if shard_path.exists() and not overwrite:
        try:
            shard = load_pilot_shard(shard_path)
            ok_wf, valid_sec = has_min_valid_waveform_duration(
                shard["ecg"],
                shard["pleth"],
                shard["art"],
                fs=int(shard["fs_waveform"]),
                min_valid_sec=min_valid_core_sec,
            )
            if ok_wf:
                print(
                    f"  [cached] case {caseid} ({cohort_group}): "
                    f"duration={shard['duration_sec']}s, valid_core={valid_sec:.1f}s"
                )
                return True, {
                    "cached": True,
                    "duration_sec": int(shard["duration_sec"]),
                    "valid_core_sec": round(valid_sec, 1),
                }
            print(
                f"  [skip-cached] case {caseid} ({cohort_group}): "
                f"only {valid_sec:.1f}s valid core waveforms (< {min_valid_core_sec}s)"
            )
            return False, {"error": f"valid_core_sec={valid_sec:.1f} < {min_valid_core_sec}"}
        except Exception as exc:
            print(f"  [warn] Could not read cached shard for case {caseid} ({exc}); redownloading ...")

    try:
        print(
            f"  [download] case {caseid} ({cohort_group}, subject={row.get('subjectid')}, "
            f"{len(case_drug_tracks)} drug tracks, {len(case_nibp_tracks)} NIBP tracks) ..."
        )
        wf_500, drugs_raw, nibp_raw = load_vitaldb_case_synchronized(
            caseid=caseid,
            core_tracks=core_map,
            drug_tracks=case_drug_tracks,
            nibp_tracks=case_nibp_tracks,
            fs_in=fs_in,
            lowrate_fs=lowrate_fs,
        )

        # Drugs and NIBP are already timestamp-anchored onto the core waveform 1 Hz timeline;
        # align_waveform_and_lowrate downsamples 500 Hz -> 125 Hz without ever truncating to
        # shorter low-rate tracks.
        lowrate_combined = {**drugs_raw, **nibp_raw}
        wf_125, lr_aligned, duration_sec = align_waveform_and_lowrate(
            waveforms_highrate=wf_500,
            lowrate_tracks=lowrate_combined,
            fs_in=fs_in,
            fs_out=fs_out,
            lowrate_fs=lowrate_fs,
            downsample_kwargs=downsample_kwargs,
        )

        ok_wf, valid_sec = has_min_valid_waveform_duration(
            wf_125["ecg"],
            wf_125["pleth"],
            wf_125["art"],
            fs=fs_out,
            min_valid_sec=min_valid_core_sec,
        )
        if not ok_wf:
            print(
                f"  [skip] case {caseid} ({cohort_group}): "
                f"only {valid_sec:.1f}s of valid core waveforms (< {min_valid_core_sec}s)"
            )
            return False, {"error": f"valid_core_sec={valid_sec:.1f} < {min_valid_core_sec}"}

        drugs_aligned = {t: lr_aligned[t] for t in case_drug_tracks}
        nibp_aligned = {t: lr_aligned[t] for t in case_nibp_tracks}

        metadata = {
            "caseid": caseid,
            "subjectid": row.get("subjectid"),
            "weight": row.get("weight"),
            "age": row.get("age"),
            "sex": row.get("sex"),
            "department": row.get("department"),
            "optype": row.get("optype"),
            "cohort_group": cohort_group,
            "intraop_vasopressor_boluses": bolus_meta,
            "duration_sec": duration_sec,
        }

        save_pilot_shard(
            output_path=shard_path,
            ecg=wf_125["ecg"],
            pleth=wf_125["pleth"],
            art=wf_125["art"],
            drugs_1hz=drugs_aligned,
            nibp_1hz=nibp_aligned,
            metadata=metadata,
            fs_waveform=fs_out,
            fs_lowrate=lowrate_fs,
        )
        print(
            f"  [saved] case {caseid} ({cohort_group}): "
            f"duration={duration_sec}s, valid_core={valid_sec:.1f}s -> {shard_path.name}"
        )
        return True, {
            "cached": False,
            "duration_sec": duration_sec,
            "valid_core_sec": round(valid_sec, 1),
        }
    except Exception as exc:
        print(f"  [skip] case {caseid} ({cohort_group}): download/alignment failed ({exc})")
        return False, {"error": str(exc)}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    urls = config["vitaldb_urls"]
    paths = config["paths"]
    sig_cfg = config["signal"]
    pilot_cfg = config["pilot"]
    tracks_cfg = config["tracks"]

    cases_csv = REPO_ROOT / paths["cases_csv"]
    trks_csv = REPO_ROOT / paths["trks_csv"]
    shards_dir = REPO_ROOT / paths["pilot_shards_dir"]
    report_json = REPO_ROOT / paths["pilot_report_json"]
    plots_dir = REPO_ROOT / paths["pilot_plots_dir"]

    shards_dir.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    cases_df, trks_df = load_or_fetch_metadata(
        cases_url=urls["cases"],
        trks_url=urls["trks"],
        cases_csv=cases_csv,
        trks_csv=trks_csv,
        force_refresh=args.refresh_meta,
    )

    discovered = discover_tracks(trks_df, config)
    core_map = discovered["core_tracks"]
    core_list = [core_map["ecg"], core_map["pleth"], core_map["art"]]
    nibp_set = set(discovered["nibp_tracks"])
    all_drug_set = set(discovered["all_drug_and_pump_tracks"])
    all_vaso_tracks = discovered["vasopressor_tracks"]
    pilot_vaso_tracks = discovered["pilot_vasopressor_tracks"]
    bolus_cols = detect_vasopressor_bolus_columns(cases_df)

    print(
        f"Discovered {len(pilot_vaso_tracks)} NEPI/PHEN tracks, "
        f"{len(all_vaso_tracks)} total vasopressor tracks, "
        f"{len(all_drug_set)} total drug/pump tracks, "
        f"{len(nibp_set)} NIBP tracks, and "
        f"{len(bolus_cols)} intraop bolus columns ({bolus_cols})."
    )

    # Precompute track sets and case rows for all core-waveform candidates
    core_caseids = get_core_waveform_caseids(trks_df, core_list)
    core_trks = trks_df[trks_df["caseid"].isin(core_caseids)][["caseid", "tname"]].drop_duplicates()
    case_to_tracks: dict[int, set[str]] = core_trks.groupby("caseid")["tname"].apply(set).to_dict()
    case_rows_by_id: dict[int, dict[str, Any]] = {
        int(r["caseid"]): r
        for r in cases_df[cases_df["caseid"].isin(core_caseids)]
        .drop_duplicates(subset=["caseid"])
        .to_dict(orient="records")
    }

    fs_in = int(sig_cfg["native_fs_hz"])
    fs_out = int(sig_cfg["target_fs_hz"])
    lowrate_fs = int(sig_cfg["lowrate_fs_hz"])
    downsample_kwargs = {
        "method": str(sig_cfg["antialias_method"]),
        "butter_order": int(sig_cfg["butter_order"]),
        "butter_cutoff_hz": float(sig_cfg["butter_cutoff_hz"]),
    }

    preferred_rate_kws = list(tracks_cfg.get("infusion_rate_preferred_keywords", ["RATE"]))
    min_active_seconds = int(pilot_cfg["min_vasopressor_active_seconds"])
    min_threshold = float(pilot_cfg["min_vasopressor_threshold"])
    max_gap_sec = int(pilot_cfg.get("max_drug_ffill_gap_sec", 10))
    min_valid_core_sec = float(pilot_cfg.get("min_valid_core_waveform_seconds", 60))

    import vitaldb

    def verify_and_cache_vaso(
        caseid: int, matched_pilot_vaso_tracks: list[str]
    ) -> tuple[bool, dict[str, Any]]:
        eval_tracks = select_rate_evaluation_tracks(
            matched_pilot_vaso_tracks,
            preferred_keywords=preferred_rate_kws,
        )
        if not eval_tracks:
            print(f"  [reject] case {caseid}: no _RATE tracks among {matched_pilot_vaso_tracks}")
            return False, {"evaluated_tracks": [], "max_track_active_seconds": 0}

        shard_path = shards_dir / f"case_{caseid}.npz"
        drug_dict: dict[str, Any] | None = None

        if shard_path.exists() and not args.overwrite:
            try:
                shard = load_pilot_shard(shard_path)
                available = {t: shard["drugs"][t] for t in eval_tracks if t in shard["drugs"]}
                if available:
                    drug_dict = available
            except Exception as exc:
                print(f"  [warn] Could not read cached shard for case {caseid}: {exc}")

        if drug_dict is None:
            try:
                arr = vitaldb.load_case(int(caseid), eval_tracks, interval=1.0 / lowrate_fs)
            except Exception as exc:
                print(f"  [skip] case {caseid}: failed loading drug tracks ({exc})")
                return False, {"error": str(exc)}

            if arr is None or arr.size == 0:
                return False, {"evaluated_tracks": eval_tracks, "max_track_active_seconds": 0}
            if arr.ndim == 1:
                arr = arr[:, None]
            drug_dict = {tname: arr[:, idx] for idx, tname in enumerate(eval_tracks)}

        ok_drug, drug_info = check_active_infusion(
            drug_dict,
            min_active_seconds=min_active_seconds,
            threshold=min_threshold,
            preferred_keywords=preferred_rate_kws,
            max_gap_sec=max_gap_sec,
        )
        if not ok_drug:
            print(
                f"  [reject] case {caseid}: max_active={drug_info['max_track_active_seconds']}s "
                f"(< {min_active_seconds}s) on {drug_info['evaluated_tracks']}"
            )
            return False, drug_info

        print(
            f"  [active] case {caseid}: max_active={drug_info['max_track_active_seconds']}s "
            f"on {drug_info['evaluated_tracks']}"
        )

        # Download, align, validate >= 60s core waveforms, and cache shard;
        # if anything fails, fall back cleanly to the next shuffled candidate.
        case_tset = case_to_tracks.get(caseid, set())
        ok_dl, dl_info = _download_and_cache_case(
            caseid=caseid,
            cohort_group="vasopressor",
            row=case_rows_by_id[caseid],
            case_drug_tracks=sorted(case_tset & all_drug_set),
            case_nibp_tracks=sorted(case_tset & nibp_set),
            core_map=core_map,
            bolus_cols=bolus_cols,
            shards_dir=shards_dir,
            fs_in=fs_in,
            fs_out=fs_out,
            lowrate_fs=lowrate_fs,
            downsample_kwargs=downsample_kwargs,
            min_valid_core_sec=min_valid_core_sec,
            overwrite=args.overwrite,
        )
        return ok_dl, {**drug_info, **dl_info}

    def verify_and_cache_control(caseid: int) -> tuple[bool, dict[str, Any]]:
        case_tset = case_to_tracks.get(caseid, set())
        return _download_and_cache_case(
            caseid=caseid,
            cohort_group="control",
            row=case_rows_by_id[caseid],
            case_drug_tracks=sorted(case_tset & all_drug_set),
            case_nibp_tracks=sorted(case_tset & nibp_set),
            core_map=core_map,
            bolus_cols=bolus_cols,
            shards_dir=shards_dir,
            fs_in=fs_in,
            fs_out=fs_out,
            lowrate_fs=lowrate_fs,
            downsample_kwargs=downsample_kwargs,
            min_valid_core_sec=min_valid_core_sec,
            overwrite=args.overwrite,
        )

    print(
        f"\nSelecting & caching deterministic pilot cohort (seed={pilot_cfg['seed']}): "
        f"{pilot_cfg['n_vasopressor_cases']} active NEPI/PHEN + "
        f"{pilot_cfg['n_control_cases']} bolus-free control cases with unique subjectids ..."
    )
    selected_cohort = select_pilot_cohort(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_list,
        pilot_vaso_tracks=pilot_vaso_tracks,
        all_vaso_tracks=all_vaso_tracks,
        n_vaso=int(pilot_cfg["n_vasopressor_cases"]),
        n_control=int(pilot_cfg["n_control_cases"]),
        seed=int(pilot_cfg["seed"]),
        verify_vaso_fn=verify_and_cache_vaso,
        verify_control_fn=verify_and_cache_control,
        bolus_columns=bolus_cols,
    )

    case_reports: list[dict[str, Any]] = []
    vaso_shards_for_plots: list[Path] = []
    control_shards_for_plots: list[Path] = []

    for item in selected_cohort:
        caseid = int(item["caseid"])
        group = item["cohort_group"]
        shard_path = shards_dir / f"case_{caseid}.npz"
        shard = load_pilot_shard(shard_path)

        metadata = dict(shard["metadata"])
        if not metadata.get("intraop_vasopressor_boluses") and item.get("intraop_vasopressor_boluses"):
            metadata["intraop_vasopressor_boluses"] = item["intraop_vasopressor_boluses"]

        summary = summarize_pilot_case(
            ecg=shard["ecg"],
            pleth=shard["pleth"],
            art=shard["art"],
            drugs_1hz=shard["drugs"],
            nibp_1hz=shard["nibp"],
            metadata=metadata,
            fs_waveform=fs_out,
            art_physio_min=float(pilot_cfg["art_physiological_min_mmhg"]),
            art_physio_max=float(pilot_cfg["art_physiological_max_mmhg"]),
        )
        summary["shard_path"] = str(shard_path.relative_to(REPO_ROOT).as_posix())
        summary["matched_pilot_vaso_tracks"] = item["matched_pilot_vaso_tracks"]
        case_reports.append(summary)

        if group == "vasopressor":
            vaso_shards_for_plots.append(shard_path)
        else:
            control_shards_for_plots.append(shard_path)

    # Generate 4 diagnostic plots (2 vasopressor + 2 control)
    n_plot_vaso = int(pilot_cfg.get("n_diagnostic_plots_vaso", 2))
    n_plot_ctrl = int(pilot_cfg.get("n_diagnostic_plots_control", 2))
    zoom_sec = int(pilot_cfg.get("zoom_window_seconds", 30))

    plot_paths: list[str] = []
    targets = (
        [(p, "vasopressor") for p in vaso_shards_for_plots[:n_plot_vaso]]
        + [(p, "control") for p in control_shards_for_plots[:n_plot_ctrl]]
    )
    print(f"\nGenerating {len(targets)} diagnostic plots in {plots_dir} ...")
    for shard_path, group in targets:
        shard = load_pilot_shard(shard_path)
        cid = shard["metadata"]["caseid"]
        out_png = plots_dir / f"case_{cid}_{group}.png"
        plot_pilot_case_diagnostics(
            shard=shard,
            output_path=out_png,
            vasopressor_track_names=all_vaso_tracks,
            zoom_window_sec=zoom_sec,
        )
        rel_png = str(out_png.relative_to(REPO_ROOT).as_posix())
        plot_paths.append(rel_png)
        print(f"  Saved plot: {rel_png}")

    report_payload = {
        "config": {
            "seed": int(pilot_cfg["seed"]),
            "native_fs_hz": fs_in,
            "target_fs_hz": fs_out,
            "lowrate_fs_hz": lowrate_fs,
            "antialias_method": downsample_kwargs["method"],
            "butter_order": downsample_kwargs["butter_order"],
            "butter_cutoff_hz": downsample_kwargs["butter_cutoff_hz"],
            "min_vasopressor_active_seconds": min_active_seconds,
            "max_drug_ffill_gap_sec": max_gap_sec,
            "min_valid_core_waveform_seconds": min_valid_core_sec,
        },
        "cohort_summary": {
            "total_cases": len(case_reports),
            "unique_subjectids": len({r["subjectid"] for r in case_reports}),
            "vasopressor_cases": sum(1 for r in case_reports if r["cohort_group"] == "vasopressor"),
            "control_cases": sum(1 for r in case_reports if r["cohort_group"] == "control"),
            "detected_bolus_columns": bolus_cols,
            "diagnostic_plots": plot_paths,
        },
        "cases": case_reports,
    }

    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    print("\n" + "=" * 92)
    print("PHASE 1 PILOT CACHE SUMMARY")
    print("=" * 92)
    print(
        f"{'CaseID':>7} {'SubjID':>8} {'Group':<12} {'Dur(m)':>7} "
        f"{'ECG%NaN':>8} {'PPG%NaN':>8} {'ART%NaN':>8} {'MAP p50':>8} {'Dept':<16}"
    )
    print("-" * 92)
    for r in case_reports:
        p50 = r["art_map_percentiles_physio"]["p50"]
        p50_str = f"{p50:.1f}" if p50 is not None else "NA"
        print(
            f"{r['caseid']:>7} {str(r['subjectid']):>8} {r['cohort_group']:<12} "
            f"{r['duration_min']:>7.1f} {r['nan_pct']['ecg']:>8.2f} "
            f"{r['nan_pct']['pleth']:>8.2f} {r['nan_pct']['art']:>8.2f} "
            f"{p50_str:>8} {str(r['department'])[:16]:<16}"
        )
    print("=" * 92)
    print(f"Saved pilot cache report JSON to: {report_json}")


if __name__ == "__main__":
    main()
