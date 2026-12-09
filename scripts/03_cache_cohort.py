#!/usr/bin/env python3
"""Phase 2 — Script 03: Resumable Full-Cohort VitalDB Caching.

Deterministically builds the Phase 2 cohort (seed=42) from core waveform cases
(SNUADC/ECG_II, SNUADC/PLETH, SNUADC/ART):
  (a) ALL vasopressor-positive core cases with any of Orchestra/PHEN_RATE,
      NEPI_RATE, DOPA_RATE, EPI_RATE, VASO_RATE, DOBU_RATE (~180 cases).
  (b) 370 control cases with strictly unique subjectids (zero overlap with
      vasopressor subjects), zero vasopressor tracks, zero vasodilator/inodilator
      pump tracks (NTG, NPS, MRN, DTZ), and zero intraoperative vasopressor
      boluses (intraop_phe, intraop_eph, intraop_epi all 0 or NaN).

Reuses Phase 1 anti-aliased 500 Hz -> 125 Hz NaN-safe resampling and timestamp-
anchored 1 Hz alignment (`load_vitaldb_case_synchronized`). Shards already
present in data/pilot_shards/ or data/cohort_shards/ are reused/skipped so the
script is 100% resumable across Colab disconnects.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vitaldb_utils import (
    _normalize_subjectid,
    align_waveform_and_lowrate,
    detect_vasopressor_bolus_columns,
    discover_tracks,
    extract_bolus_metadata,
    get_core_waveform_caseids,
    has_min_valid_waveform_duration,
    load_config,
    load_or_fetch_metadata,
    load_pilot_shard,
    load_vitaldb_case_synchronized,
    save_pilot_shard,
)


def select_phase2_cohort_candidates(
    cases_df: pd.DataFrame,
    trks_df: pd.DataFrame,
    core_tracks: Sequence[str],
    vaso_rate_tracks: Sequence[str],
    all_vaso_tracks: Sequence[str],
    vasodilator_exclude_keywords: Sequence[str] = ("NTG", "NPS", "MRN", "DTZ"),
    seed: int = 42,
    bolus_columns: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Deterministically partition core-waveform cases into vasopressor list and shuffled control pool.

    Returns:
      - vaso_cases: ALL core cases having any track in vaso_rate_tracks (sorted by caseid).
      - control_pool: Deterministically shuffled (seed=seed) control candidates with strictly
        unique subjectids (1 candidate per subjectid, zero overlap with vasopressor subjectids,
        zero vasopressor tracks, zero vasodilator/inodilator tracks, and zero intraop boluses).
      - detected_bolus_cols: List of dynamically detected intraop vasopressor bolus columns.
    """
    core_caseids = get_core_waveform_caseids(trks_df, core_tracks)
    core_trks = trks_df[trks_df["caseid"].isin(core_caseids)][["caseid", "tname"]].drop_duplicates()
    case_to_tracks: dict[int, set[str]] = core_trks.groupby("caseid")["tname"].apply(set).to_dict()

    detected_bolus_cols = (
        list(bolus_columns)
        if bolus_columns is not None
        else detect_vasopressor_bolus_columns(cases_df)
    )

    eligible_cases = cases_df[cases_df["caseid"].isin(core_caseids)].copy()
    eligible_cases = eligible_cases.dropna(subset=["subjectid"]).drop_duplicates(subset=["caseid"])
    eligible_cases = eligible_cases.sort_values("caseid", kind="mergesort").reset_index(drop=True)

    vaso_rate_set = set(vaso_rate_tracks)
    all_vaso_set = set(all_vaso_tracks)
    dilator_kws = [k.lower() for k in vasodilator_exclude_keywords]

    vaso_cases: list[dict[str, Any]] = []
    vaso_subjectids: set[Any] = set()
    raw_control_rows: list[dict[str, Any]] = []

    # First pass: collect ALL vasopressor-positive core cases and their subjectids
    for row in eligible_cases.to_dict(orient="records"):
        cid = int(row["caseid"])
        sid = _normalize_subjectid(row["subjectid"])
        tset = case_to_tracks.get(cid, set())
        matched_vaso_rates = sorted(tset & vaso_rate_set)
        bolus_vals = extract_bolus_metadata(row, detected_bolus_cols)

        if matched_vaso_rates:
            vaso_subjectids.add(sid)
            vaso_cases.append(
                {
                    "caseid": cid,
                    "subjectid": sid,
                    "cohort_group": "vasopressor",
                    "matched_vaso_rate_tracks": matched_vaso_rates,
                    "intraop_vasopressor_boluses": bolus_vals,
                    "row": row,
                }
            )

    # Second pass: collect strictly eligible control candidates (no overlap with vaso_subjectids)
    for row in eligible_cases.to_dict(orient="records"):
        cid = int(row["caseid"])
        sid = _normalize_subjectid(row["subjectid"])
        if sid in vaso_subjectids:
            continue

        tset = case_to_tracks.get(cid, set())
        if tset & all_vaso_set:
            continue
        if any(any(kw in t.lower() for kw in dilator_kws) for t in tset):
            continue

        bolus_vals = extract_bolus_metadata(row, detected_bolus_cols)
        if any((v is not None and v > 0.0) for v in bolus_vals.values()):
            continue

        raw_control_rows.append(
            {
                "caseid": cid,
                "subjectid": sid,
                "cohort_group": "control",
                "matched_vaso_rate_tracks": [],
                "intraop_vasopressor_boluses": bolus_vals,
                "row": row,
            }
        )

    # Deterministically shuffle control candidates and keep at most 1 case per unique subjectid
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw_control_rows))
    seen_control_sids: set[Any] = set()
    control_pool: list[dict[str, Any]] = []
    for idx in order:
        cand = raw_control_rows[int(idx)]
        sid = cand["subjectid"]
        if sid in seen_control_sids:
            continue
        seen_control_sids.add(sid)
        control_pool.append(cand)

    return vaso_cases, control_pool, detected_bolus_cols


def _cache_single_case(
    item: Mapping[str, Any],
    case_drug_tracks: Sequence[str],
    case_nibp_tracks: Sequence[str],
    core_map: Mapping[str, str],
    pilot_shards_dir: Path,
    cohort_shards_dir: Path,
    fs_in: int,
    fs_out: int,
    lowrate_fs: int,
    downsample_kwargs: Mapping[str, Any],
    min_valid_core_sec: float,
    overwrite: bool,
) -> dict[str, Any]:
    """Reuse existing shard or download, resample, validate, and save one cohort shard."""
    cid = int(item["caseid"])
    sid = item["subjectid"]
    group = str(item["cohort_group"])
    row = item["row"]
    bolus_meta = item["intraop_vasopressor_boluses"]

    cohort_path = cohort_shards_dir / f"case_{cid}.npz"
    pilot_path = pilot_shards_dir / f"case_{cid}.npz"

    # 1. Resumable fast path: already in cohort_shards/
    if cohort_path.exists() and not overwrite:
        try:
            shard = load_pilot_shard(cohort_path)
            ok_wf, valid_sec = has_min_valid_waveform_duration(
                shard["ecg"],
                shard["pleth"],
                shard["art"],
                fs=int(shard["fs_waveform"]),
                min_valid_sec=min_valid_core_sec,
            )
            if ok_wf:
                return {
                    "caseid": cid,
                    "subjectid": sid,
                    "cohort_group": group,
                    "status": "reused_cohort_shard",
                    "duration_sec": int(shard["duration_sec"]),
                    "valid_core_sec": round(valid_sec, 1),
                    "shard_path": str(cohort_path.relative_to(REPO_ROOT).as_posix()),
                }
        except Exception as exc:
            print(f"  [warn] Corrupted cohort shard case_{cid}.npz ({exc}); redownloading ...")

    # 2. Resumable fast path: already cached in Phase 1 pilot_shards/
    if pilot_path.exists() and not overwrite:
        try:
            shard = load_pilot_shard(pilot_path)
            ok_wf, valid_sec = has_min_valid_waveform_duration(
                shard["ecg"],
                shard["pleth"],
                shard["art"],
                fs=int(shard["fs_waveform"]),
                min_valid_sec=min_valid_core_sec,
            )
            if ok_wf:
                cohort_shards_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pilot_path, cohort_path)
                try:
                    rel_path = str(cohort_path.relative_to(REPO_ROOT).as_posix())
                except ValueError:
                    rel_path = str(cohort_path.as_posix())
                return {
                    "caseid": cid,
                    "subjectid": sid,
                    "cohort_group": group,
                    "status": "reused_pilot_shard",
                    "duration_sec": int(shard["duration_sec"]),
                    "valid_core_sec": round(valid_sec, 1),
                    "shard_path": rel_path,
                }
        except Exception as exc:
            print(f"  [warn] Could not reuse pilot shard case_{cid}.npz ({exc}); downloading ...")

    # 3. Download, resample, validate, and save
    try:
        wf_500, drugs_raw, nibp_raw = load_vitaldb_case_synchronized(
            caseid=cid,
            core_tracks=core_map,
            drug_tracks=case_drug_tracks,
            nibp_tracks=case_nibp_tracks,
            fs_in=fs_in,
            lowrate_fs=lowrate_fs,
        )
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
            return {
                "caseid": cid,
                "subjectid": sid,
                "cohort_group": group,
                "status": "skipped_short_waveforms",
                "duration_sec": int(duration_sec),
                "valid_core_sec": round(valid_sec, 1),
                "error": f"valid_core_sec={valid_sec:.1f} < {min_valid_core_sec}",
            }

        drugs_aligned = {t: lr_aligned[t] for t in case_drug_tracks}
        nibp_aligned = {t: lr_aligned[t] for t in case_nibp_tracks}
        metadata = {
            "caseid": cid,
            "subjectid": sid,
            "weight": row.get("weight"),
            "age": row.get("age"),
            "sex": row.get("sex"),
            "department": row.get("department"),
            "optype": row.get("optype"),
            "cohort_group": group,
            "intraop_vasopressor_boluses": bolus_meta,
            "duration_sec": duration_sec,
        }
        save_pilot_shard(
            output_path=cohort_path,
            ecg=wf_125["ecg"],
            pleth=wf_125["pleth"],
            art=wf_125["art"],
            drugs_1hz=drugs_aligned,
            nibp_1hz=nibp_aligned,
            metadata=metadata,
            fs_waveform=fs_out,
            fs_lowrate=lowrate_fs,
        )
        return {
            "caseid": cid,
            "subjectid": sid,
            "cohort_group": group,
            "status": "downloaded",
            "duration_sec": int(duration_sec),
            "valid_core_sec": round(valid_sec, 1),
            "shard_path": str(cohort_path.relative_to(REPO_ROOT).as_posix()),
        }
    except Exception as exc:
        return {
            "caseid": cid,
            "subjectid": sid,
            "cohort_group": group,
            "status": "failed_download",
            "error": str(exc),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resumable Phase 2 full-cohort VitalDB shard caching."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "phase2.yaml"),
        help="Path to phase2.yaml configuration file.",
    )
    parser.add_argument(
        "--refresh-meta",
        action="store_true",
        help="Force redownload of cases.csv and trks.csv.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload and overwrite existing shards.",
    )
    return parser.parse_args()


def _write_cache_report(
    report_path: Path,
    config: Mapping[str, Any],
    detected_bolus_cols: Sequence[str],
    n_vaso_candidates: int,
    n_control_target: int,
    results: Sequence[Mapping[str, Any]],
) -> None:
    ok_statuses = {"downloaded", "reused_cohort_shard", "reused_pilot_shard"}
    cached = [r for r in results if r["status"] in ok_statuses]
    failed = [r for r in results if r["status"] not in ok_statuses]

    payload = {
        "config": {
            "seed": int(config["cohort"]["seed"]),
            "n_control_target": int(n_control_target),
            "min_valid_core_waveform_seconds": float(config["cohort"]["min_valid_core_waveform_seconds"]),
            "detected_bolus_columns": list(detected_bolus_cols),
        },
        "summary": {
            "vasopressor_candidates": int(n_vaso_candidates),
            "total_attempted": len(results),
            "total_cached": len(cached),
            "cached_vasopressor": sum(1 for r in cached if r["cohort_group"] == "vasopressor"),
            "cached_control": sum(1 for r in cached if r["cohort_group"] == "control"),
            "reused_cohort_shard": sum(1 for r in cached if r["status"] == "reused_cohort_shard"),
            "reused_pilot_shard": sum(1 for r in cached if r["status"] == "reused_pilot_shard"),
            "newly_downloaded": sum(1 for r in cached if r["status"] == "downloaded"),
            "failed_or_skipped": len(failed),
            "unique_cached_subjects": len({r["subjectid"] for r in cached}),
        },
        "failed_and_skipped_cases": failed,
        "cached_cases": cached,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    urls = config["vitaldb_urls"]
    paths = config["paths"]
    sig_cfg = config["signal"]
    cohort_cfg = config["cohort"]
    tracks_cfg = config["tracks"]

    cases_csv = REPO_ROOT / paths["cases_csv"]
    trks_csv = REPO_ROOT / paths["trks_csv"]
    pilot_shards_dir = REPO_ROOT / paths["pilot_shards_dir"]
    cohort_shards_dir = REPO_ROOT / paths["cohort_shards_dir"]
    report_json = REPO_ROOT / paths["cache_report_json"]

    cohort_shards_dir.mkdir(parents=True, exist_ok=True)
    report_json.parent.mkdir(parents=True, exist_ok=True)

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
    vaso_rate_tracks = list(tracks_cfg["vasopressor_rate_tracks"])
    dilator_kws = list(tracks_cfg.get("vasodilator_exclude_keywords", ["NTG", "NPS", "MRN", "DTZ"]))

    vaso_cases, control_pool, bolus_cols = select_phase2_cohort_candidates(
        cases_df=cases_df,
        trks_df=trks_df,
        core_tracks=core_list,
        vaso_rate_tracks=vaso_rate_tracks,
        all_vaso_tracks=all_vaso_tracks,
        vasodilator_exclude_keywords=dilator_kws,
        seed=int(cohort_cfg["seed"]),
    )

    n_control_target = int(cohort_cfg["n_control_cases"])
    print(
        f"Cohort selection (seed={cohort_cfg['seed']}): "
        f"{len(vaso_cases)} vasopressor-positive core cases, "
        f"{len(control_pool)} eligible unique-subject control candidates "
        f"(target: {n_control_target}), bolus columns: {bolus_cols}"
    )

    # Precompute track sets for all candidate cases
    all_cand_cids = {c["caseid"] for c in vaso_cases} | {c["caseid"] for c in control_pool}
    sub_trks = trks_df[trks_df["caseid"].isin(all_cand_cids)][["caseid", "tname"]].drop_duplicates()
    case_to_tracks: dict[int, set[str]] = sub_trks.groupby("caseid")["tname"].apply(set).to_dict()

    fs_in = int(sig_cfg["native_fs_hz"])
    fs_out = int(sig_cfg["target_fs_hz"])
    lowrate_fs = int(sig_cfg["lowrate_fs_hz"])
    min_valid_core_sec = float(cohort_cfg["min_valid_core_waveform_seconds"])
    progress_every = int(cohort_cfg.get("progress_every_n", 10))
    downsample_kwargs = {
        "method": str(sig_cfg["antialias_method"]),
        "butter_order": int(sig_cfg["butter_order"]),
        "butter_cutoff_hz": float(sig_cfg["butter_cutoff_hz"]),
    }

    ok_statuses = {"downloaded", "reused_cohort_shard", "reused_pilot_shard"}
    results: list[dict[str, Any]] = []
    cached_vaso = 0
    cached_control = 0
    total_target = len(vaso_cases) + n_control_target

    # (a) Cache ALL vasopressor-positive core cases
    print(f"\n[Arm 1/2] Caching {len(vaso_cases)} vasopressor-positive core cases ...")
    for idx, item in enumerate(vaso_cases, start=1):
        cid = int(item["caseid"])
        tset = case_to_tracks.get(cid, set())
        res = _cache_single_case(
            item=item,
            case_drug_tracks=sorted(tset & all_drug_set),
            case_nibp_tracks=sorted(tset & nibp_set),
            core_map=core_map,
            pilot_shards_dir=pilot_shards_dir,
            cohort_shards_dir=cohort_shards_dir,
            fs_in=fs_in,
            fs_out=fs_out,
            lowrate_fs=lowrate_fs,
            downsample_kwargs=downsample_kwargs,
            min_valid_core_sec=min_valid_core_sec,
            overwrite=args.overwrite,
        )
        results.append(res)
        if res["status"] in ok_statuses:
            cached_vaso += 1
        else:
            print(f"  [{res['status']}] vaso case {cid}: {res.get('error', '')}")

        if idx % progress_every == 0 or idx == len(vaso_cases):
            print(
                f"  Progress [vaso {idx}/{len(vaso_cases)}]: "
                f"cached={cached_vaso}, failed/skipped={idx - cached_vaso}"
            )
            _write_cache_report(
                report_json, config, bolus_cols, len(vaso_cases), n_control_target, results
            )

    # (b) Cache 370 unique-subject control cases (falling back to next shuffled candidate on failure)
    print(f"\n[Arm 2/2] Caching {n_control_target} bolus-free unique-subject control cases ...")
    ctrl_attempted = 0
    for item in control_pool:
        if cached_control >= n_control_target:
            break
        ctrl_attempted += 1
        cid = int(item["caseid"])
        tset = case_to_tracks.get(cid, set())
        res = _cache_single_case(
            item=item,
            case_drug_tracks=sorted(tset & all_drug_set),
            case_nibp_tracks=sorted(tset & nibp_set),
            core_map=core_map,
            pilot_shards_dir=pilot_shards_dir,
            cohort_shards_dir=cohort_shards_dir,
            fs_in=fs_in,
            fs_out=fs_out,
            lowrate_fs=lowrate_fs,
            downsample_kwargs=downsample_kwargs,
            min_valid_core_sec=min_valid_core_sec,
            overwrite=args.overwrite,
        )
        results.append(res)
        if res["status"] in ok_statuses:
            cached_control += 1
        else:
            print(f"  [{res['status']}] control case {cid}: {res.get('error', '')}")

        if ctrl_attempted % progress_every == 0 or cached_control == n_control_target:
            print(
                f"  Progress [control cached {cached_control}/{n_control_target} "
                f"(attempted {ctrl_attempted}) | total cached {cached_vaso + cached_control}/{total_target}]"
            )
            _write_cache_report(
                report_json, config, bolus_cols, len(vaso_cases), n_control_target, results
            )

    _write_cache_report(
        report_json, config, bolus_cols, len(vaso_cases), n_control_target, results
    )

    print("\n" + "=" * 78)
    print("PHASE 2 FULL-COHORT CACHING COMPLETE")
    print("=" * 78)
    print(f"  Vasopressor cases cached : {cached_vaso} / {len(vaso_cases)}")
    print(f"  Control cases cached     : {cached_control} / {n_control_target}")
    print(f"  Total shards cached      : {cached_vaso + cached_control}")
    print(f"  Failed / skipped         : {sum(1 for r in results if r['status'] not in ok_statuses)}")
    print(f"  Report saved to          : {report_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()
