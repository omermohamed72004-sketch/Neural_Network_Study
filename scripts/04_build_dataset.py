#!/usr/bin/env python3
"""Phase 2 — Script 04: Dataset Export, Leak-Free 5-Fold CV & Mandatory SQI Audit Gate.

Processes all cached shards in data/cohort_shards/ into:
  - Per-case clean processed shards in data/processed/cases/case_{caseid}.npz
    storing float32 [ECG, PPG] input waveforms of shape (N_clean, 2, 1250)
    (ART is strictly excluded from inputs and stored only as regression targets),
    KVO-filtered drug/context/PPG feature vectors, BP_0 calibration anchors,
    and BP targets.
  - data/processed/windows_index.parquet with one row per clean window and
    leak-free 5-fold StratifiedGroupKFold assignments grouped strictly by subjectid.
  - artifacts/phase2_sqi_report.json containing overall drop rates, per-flag SQI
    breakdowns, critical vasopressor/hypotension bias audit, and 5-fold CV summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (
    extract_all_window_drug_context,
    extract_case_clean_dataset,
)
from src.sqi import SQI_FLAG_NAMES, evaluate_case_sqi
from src.vitaldb_utils import _normalize_subjectid, load_config, load_pilot_shard


def assign_stratified_group_folds(
    case_records: Sequence[Mapping[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[int, int]:
    """Assign deterministic StratifiedGroupKFold splits grouped strictly by subjectid.

    Stratifies by `(has_active_vaso_ge_5min, department)`. Rare strata with fewer
    than `n_splits` unique subjects are collapsed to `(has_active_vaso_ge_5min, "OTHER")`
    for stratification stability while strictly enforcing zero subjectid overlap across folds.
    """
    if not case_records:
        return {}

    df = pd.DataFrame(
        [
            {
                "caseid": int(r["caseid"]),
                "subjectid": _normalize_subjectid(r["subjectid"]),
                "has_active_vaso_ge_5min": int(bool(r["has_active_vaso_ge_5min"])),
                "department": str(r.get("department") or "<MISSING>"),
            }
            for r in case_records
        ]
    )
    df = df.sort_values("caseid", kind="mergesort").reset_index(drop=True)

    # Collapse strata with < n_splits unique subjects into (active_vaso, "Other_dept")
    # and enforce a consistent subject-level stratum so multi-case subjects stratify cleanly.
    subj_active = df.groupby("subjectid")["has_active_vaso_ge_5min"].max()
    subj_dept = df.groupby("subjectid")["department"].first()
    df["subj_active"] = df["subjectid"].map(subj_active)
    df["subj_dept"] = df["subjectid"].map(subj_dept)

    raw_stratum = df["subj_active"].astype(str) + "|" + df["subj_dept"].astype(str)
    stratum_subj_counts = df.assign(_s=raw_stratum).groupby("_s")["subjectid"].nunique()
    collapsed = pd.Series(
        [
            s if stratum_subj_counts[s] >= n_splits else f"{a}|Other_dept"
            for s, a in zip(raw_stratum, df["subj_active"])
        ],
        index=df.index,
    )
    # If any collapsed bucket still has < n_splits unique subjects (e.g. tiny cohort),
    # merge remaining rare strata so StratifiedGroupKFold runs with zero warnings.
    collapsed_counts = df.assign(_s=collapsed).groupby("_s")["subjectid"].nunique()
    if (collapsed_counts < n_splits).any():
        merged = pd.Series(
            [s if collapsed_counts[s] >= n_splits else "Other_rare" for s in collapsed],
            index=df.index,
        )
        merged_counts = df.assign(_s=merged).groupby("_s")["subjectid"].nunique()
        if (merged_counts < n_splits).any():
            y_strat = np.zeros(len(df), dtype=np.int32)
        else:
            y_strat = merged.to_numpy(dtype=object)
    else:
        y_strat = collapsed.to_numpy(dtype=object)

    n_unique_subjects = int(df["subjectid"].nunique())
    if n_unique_subjects < n_splits:
        raise ValueError(
            f"Cannot build {n_splits}-fold subject-level CV with only {n_unique_subjects} unique subjects."
        )

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    groups = df["subjectid"].astype(str).to_numpy()
    case_to_fold: dict[int, int] = {}

    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, y_strat, groups=groups)):
        for row_i in val_idx:
            case_to_fold[int(df.loc[row_i, "caseid"])] = int(fold_idx)

    # Hard leakage assertion: zero subjectid overlap across any pair of folds
    fold_to_subjects: dict[int, set[Any]] = {f: set() for f in range(n_splits)}
    for _, row in df.iterrows():
        cid = int(row["caseid"])
        if cid not in case_to_fold:
            raise AssertionError(f"Case {cid} was not assigned to any CV fold!")
        fold_to_subjects[case_to_fold[cid]].add(row["subjectid"])

    for i in range(n_splits):
        for j in range(i + 1, n_splits):
            overlap = fold_to_subjects[i] & fold_to_subjects[j]
            if overlap:
                raise AssertionError(
                    f"Subject leakage detected between fold {i} and fold {j}: {sorted(overlap)[:5]}"
                )

    return case_to_fold


def _pct(num: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(100.0 * float(num) / float(den), 3)


def build_processed_dataset_from_shards(
    shard_paths: Sequence[Path],
    processed_shards_dir: Path,
    windows_index_path: Path,
    sqi_report_path: Path,
    config: Mapping[str, Any],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run SQI, feature/target extraction, 5-fold CV, dataset export, and bias audit on shards."""
    processed_shards_dir.mkdir(parents=True, exist_ok=True)
    windows_index_path.parent.mkdir(parents=True, exist_ok=True)
    sqi_report_path.parent.mkdir(parents=True, exist_ok=True)

    sqi_cfg = config.get("sqi", {})
    feat_cfg = config.get("features", {})
    tracks_cfg = config.get("tracks", {})
    cv_cfg = config.get("cv", {})

    window_sec = int(sqi_cfg.get("window_sec", 10))
    active_vaso_min_sec = int(cv_cfg.get("active_vaso_min_seconds", 300))
    n_splits = int(cv_cfg.get("n_splits", 5))
    cv_seed = int(cv_cfg.get("seed", 42))
    nibp_map_track = str(tracks_cfg.get("nibp_map_track", "Solar8000/NIBP_MBP"))
    anaesthetic_ce_tracks = tracks_cfg.get("anaesthetic_ce_tracks")

    # Audit accumulators across ALL loaded shards (raw windows)
    total_cases_loaded = 0
    skipped_cases: list[dict[str, Any]] = []
    skipped_missing_weight_vaso_cases: list[int] = []
    weight_missing_cases: list[int] = []

    total_raw_windows = 0
    total_clean_windows_all_loaded = 0
    flag_counts: dict[str, int] = {name: 0 for name in SQI_FLAG_NAMES}

    # Critical bias audit accumulators (evaluated over ALL raw windows of loaded shards)
    bias_counts = {
        "vaso_active_true": {"raw": 0, "passed": 0},
        "vaso_active_false": {"raw": 0, "passed": 0},
        "hypotensive_map_35_to_65": {"raw": 0, "passed": 0},
        "normotensive_map_65_to_180": {"raw": 0, "passed": 0},
        "normotensive_map_ge_65": {"raw": 0, "passed": 0},
    }

    staged_cases: list[dict[str, Any]] = []

    # Sort deterministically by caseid extracted from filename
    sorted_paths = sorted(shard_paths, key=lambda p: p.name)

    for shard_path in sorted_paths:
        try:
            shard = load_pilot_shard(shard_path)
        except Exception as exc:
            skipped_cases.append({"shard": shard_path.name, "reason": f"load_error: {exc}"})
            continue

        total_cases_loaded += 1
        meta = shard["metadata"]
        cid = int(meta["caseid"])
        sid = _normalize_subjectid(meta["subjectid"])
        fs = int(shard["fs_waveform"])
        duration_sec = int(shard["duration_sec"])

        sqi_res = evaluate_case_sqi(
            ecg=shard["ecg"],
            pleth=shard["pleth"],
            art=shard["art"],
            fs=fs,
            sqi_config=sqi_cfg,
        )
        n_raw = int(sqi_res["n_windows"])
        passed_mask = np.asarray(sqi_res["passed"], dtype=bool)
        n_clean = int(np.sum(passed_mask))

        total_raw_windows += n_raw
        total_clean_windows_all_loaded += n_clean
        for name in SQI_FLAG_NAMES:
            flag_counts[name] += int(np.sum(sqi_res["flags"][name]))

        drug_ctx = extract_all_window_drug_context(
            drugs_1hz=shard["drugs"],
            duration_sec=duration_sec,
            window_starts_sec=sqi_res["window_starts_sec"],
            window_sec=window_sec,
            weight_kg=meta.get("weight"),
            feature_config=feat_cfg,
            anaesthetic_ce_tracks=anaesthetic_ce_tracks,
        )
        if drug_ctx["weight_missing"]:
            weight_missing_cases.append(cid)
            print(f"  [warn] case {cid}: missing/invalid weight ({meta.get('weight')}); normalized rates set to NaN.")

        # Update critical bias audit accumulators across ALL raw windows
        vaso_win = np.asarray(drug_ctx["vaso_active"], dtype=bool)
        bias_counts["vaso_active_true"]["raw"] += int(np.sum(vaso_win))
        bias_counts["vaso_active_true"]["passed"] += int(np.sum(vaso_win & passed_mask))
        bias_counts["vaso_active_false"]["raw"] += int(np.sum(~vaso_win))
        bias_counts["vaso_active_false"]["passed"] += int(np.sum((~vaso_win) & passed_mask))

        art_map = np.asarray(sqi_res["window_art_stats"]["map"], dtype=np.float64)
        finite_map = np.isfinite(art_map)
        hypo_mask = finite_map & (art_map >= 35.0) & (art_map < 65.0)
        normo_physio_mask = finite_map & (art_map >= 65.0) & (art_map <= 180.0)
        normo_ge65_mask = finite_map & (art_map >= 65.0)

        bias_counts["hypotensive_map_35_to_65"]["raw"] += int(np.sum(hypo_mask))
        bias_counts["hypotensive_map_35_to_65"]["passed"] += int(np.sum(hypo_mask & passed_mask))
        bias_counts["normotensive_map_65_to_180"]["raw"] += int(np.sum(normo_physio_mask))
        bias_counts["normotensive_map_65_to_180"]["passed"] += int(np.sum(normo_physio_mask & passed_mask))
        bias_counts["normotensive_map_ge_65"]["raw"] += int(np.sum(normo_ge65_mask))
        bias_counts["normotensive_map_ge_65"]["passed"] += int(np.sum(normo_ge65_mask & passed_mask))

        # Assemble strictly post-calibration clean-window dataset (returns None if
        # < min_clean post-cal windows OR active vasopressor with missing weight)
        clean_ds = extract_case_clean_dataset(
            shard=shard,
            sqi_result=sqi_res,
            drug_context=drug_ctx,
            feature_config=feat_cfg,
            nibp_map_track=nibp_map_track,
        )
        if clean_ds is None:
            is_missing_wt_vaso = (
                bool(drug_ctx["weight_missing"])
                and int(drug_ctx["total_active_vaso_seconds"]) > 0
            )
            if is_missing_wt_vaso:
                skipped_missing_weight_vaso_cases.append(cid)
                reason = "missing_weight_with_active_vasopressor"
            else:
                reason = "insufficient_post_calibration_clean_windows"
            skipped_cases.append(
                {
                    "caseid": cid,
                    "subjectid": sid,
                    "cohort_group": meta.get("cohort_group", ""),
                    "n_raw_windows": n_raw,
                    "n_clean_windows": n_clean,
                    "reason": reason,
                }
            )
            continue

        has_active_vaso_ge_5min = int(drug_ctx["total_active_vaso_seconds"]) >= active_vaso_min_sec
        staged_cases.append(
            {
                "caseid": cid,
                "subjectid": sid,
                "cohort_group": str(meta.get("cohort_group", "")),
                "department": str(meta.get("department", "")),
                "optype": str(meta.get("optype", "")),
                "age": meta.get("age"),
                "sex": str(meta.get("sex", "")),
                "weight": drug_ctx["weight_kg"],
                "weight_missing": bool(drug_ctx["weight_missing"]),
                "intraop_vasopressor_boluses": dict(meta.get("intraop_vasopressor_boluses") or {}),
                "total_active_vaso_seconds": int(drug_ctx["total_active_vaso_seconds"]),
                "has_active_vaso_ge_5min": bool(has_active_vaso_ge_5min),
                "n_raw_windows": n_raw,
                "n_clean_windows": int(clean_ds["waveforms"].shape[0]),
                "clean_ds": clean_ds,
            }
        )

    # Assign leak-free 5-fold StratifiedGroupKFold splits strictly grouped by subjectid
    case_to_fold = assign_stratified_group_folds(
        staged_cases,
        n_splits=n_splits,
        seed=cv_seed,
    )

    # Export per-case processed .npz shards and build windows_index DataFrame
    index_frames: list[pd.DataFrame] = []
    fold_summary_rows: list[dict[str, Any]] = []
    kept_clean_windows_total = 0

    for rec in staged_cases:
        cid = int(rec["caseid"])
        sid = rec["subjectid"]
        fold = int(case_to_fold[cid])
        clean_ds = rec["clean_ds"]
        cal = clean_ds["cal_anchor"]
        n_clean = int(clean_ds["waveforms"].shape[0])
        kept_clean_windows_total += n_clean

        out_shard = processed_shards_dir / f"case_{cid}.npz"
        try:
            rel_shard_path = str(out_shard.relative_to(repo_root).as_posix())
        except ValueError:
            rel_shard_path = str(out_shard.as_posix())

        case_meta = {
            "caseid": cid,
            "subjectid": sid,
            "fold": fold,
            "cohort_group": rec["cohort_group"],
            "department": rec["department"],
            "optype": rec["optype"],
            "age": rec["age"],
            "sex": rec["sex"],
            "weight": rec["weight"],
            "weight_missing": rec["weight_missing"],
            "intraop_vasopressor_boluses": rec["intraop_vasopressor_boluses"],
            "total_active_vaso_seconds": rec["total_active_vaso_seconds"],
            "has_active_vaso_ge_5min": rec["has_active_vaso_ge_5min"],
            "cal_anchor": cal,
            "n_raw_windows": rec["n_raw_windows"],
            "n_clean_windows": n_clean,
        }

        np.savez_compressed(
            out_shard,
            waveforms=clean_ds["waveforms"],  # (N_clean, 2, 1250) float32 [ECG, PPG] only
            features=clean_ds["features"],
            feature_names=np.asarray(clean_ds["feature_names"], dtype=str),
            targets=clean_ds["targets"],
            target_names=np.asarray(clean_ds["target_names"], dtype=str),
            t_start_sec=clean_ds["t_start_sec"],
            vaso_active=clean_ds["vaso_active"],
            fold=np.int32(fold),
            cal_anchor=np.asarray(
                [cal["map_0"], cal["sbp_0"], cal["dbp_0"], cal["ppg_amp_0"]],
                dtype=np.float32,
            ),
            metadata_json=np.asarray(json.dumps(case_meta), dtype=str),
        )

        cols = clean_ds["clean_columns"]
        nibp_val = float("nan") if cal["nibp_map_0"] is None else float(cal["nibp_map_0"])
        nibp_off = (
            float("nan")
            if cal["nibp_map_0_offset_sec"] is None
            else float(cal["nibp_map_0_offset_sec"])
        )
        weight_val = float("nan") if rec["weight"] is None else float(rec["weight"])

        case_df = pd.DataFrame(
            {
                "caseid": np.full(n_clean, cid, dtype=np.int64),
                "subjectid": [sid] * n_clean,
                "fold": np.full(n_clean, fold, dtype=np.int32),
                "window_idx": np.arange(n_clean, dtype=np.int32),
                "t_start_sec": cols["t_start_sec"],
                "cohort_group": [rec["cohort_group"]] * n_clean,
                "department": [rec["department"]] * n_clean,
                "weight": np.full(n_clean, weight_val, dtype=np.float32),
                "weight_missing": np.full(n_clean, rec["weight_missing"], dtype=bool),
                "has_active_vaso_ge_5min": np.full(n_clean, rec["has_active_vaso_ge_5min"], dtype=bool),
                "vaso_active": cols["vaso_active"],
                "map": cols["map"],
                "sbp": cols["sbp"],
                "dbp": cols["dbp"],
                "delta_map": cols["delta_map"],
                "delta_sbp": cols["delta_sbp"],
                "delta_dbp": cols["delta_dbp"],
                "map_0": np.full(n_clean, cal["map_0"], dtype=np.float32),
                "sbp_0": np.full(n_clean, cal["sbp_0"], dtype=np.float32),
                "dbp_0": np.full(n_clean, cal["dbp_0"], dtype=np.float32),
                "nibp_map_0": np.full(n_clean, nibp_val, dtype=np.float32),
                "nibp_map_0_offset_sec": np.full(n_clean, nibp_off, dtype=np.float32),
                "time_since_cal_sec": cols["time_since_cal_sec"],
                "ppg_amp": cols["ppg_amp"],
                "ppg_amp_ratio": cols["ppg_amp_ratio"],
                "ppf20_ce_10s": cols["ppf20_ce_10s"],
                "rftn_ce_10s": cols["rftn_ce_10s"],
                "processed_shard_path": [rel_shard_path] * n_clean,
            }
        )
        index_frames.append(case_df)

    windows_index_df = (
        pd.concat(index_frames, ignore_index=True) if index_frames else pd.DataFrame()
    )
    if windows_index_path.suffix.lower() == ".parquet":
        windows_index_df.to_parquet(windows_index_path, index=False)
    else:
        windows_index_df.to_csv(windows_index_path, index=False)

    # Build 5-fold CV summary table
    for fold_idx in range(n_splits):
        fold_cases = [r for r in staged_cases if case_to_fold[int(r["caseid"])] == fold_idx]
        fold_subjects = {r["subjectid"] for r in fold_cases}
        active_vaso_subjects = {r["subjectid"] for r in fold_cases if r["has_active_vaso_ge_5min"]}
        fold_clean_wins = sum(int(r["n_clean_windows"]) for r in fold_cases)
        fold_vaso_active_wins = sum(
            int(np.sum(r["clean_ds"]["vaso_active"])) for r in fold_cases
        )
        fold_summary_rows.append(
            {
                "fold": fold_idx,
                "cases": len(fold_cases),
                "unique_subjects": len(fold_subjects),
                "active_vaso_subjects": len(active_vaso_subjects),
                "clean_windows": fold_clean_wins,
                "vaso_active_windows": fold_vaso_active_wins,
            }
        )

    # Assemble mandatory Phase 2 SQI & bias audit report
    flag_breakdown = {
        name: {
            "rejected_windows": int(flag_counts[name]),
            "drop_rate_pct": _pct(flag_counts[name], total_raw_windows),
        }
        for name in SQI_FLAG_NAMES
    }

    def _bias_entry(key: str) -> dict[str, Any]:
        raw_n = int(bias_counts[key]["raw"])
        pass_n = int(bias_counts[key]["passed"])
        return {
            "raw_windows": raw_n,
            "clean_windows": pass_n,
            "pass_rate_pct": _pct(pass_n, raw_n),
        }

    overall_drop_windows = total_raw_windows - total_clean_windows_all_loaded
    report: dict[str, Any] = {
        "overview": {
            "total_cases_loaded": total_cases_loaded,
            "cases_kept": len(staged_cases),
            "cases_skipped": len(skipped_cases),
            "unique_kept_subjects": len({r["subjectid"] for r in staged_cases}),
            "cases_missing_weight": len(weight_missing_cases),
            "missing_weight_caseids": sorted(weight_missing_cases),
            "skipped_missing_weight_vaso_count": len(skipped_missing_weight_vaso_cases),
            "total_raw_windows": total_raw_windows,
            "total_clean_windows_all_loaded": total_clean_windows_all_loaded,
            "total_clean_windows_exported": kept_clean_windows_total,
            "overall_pass_rate_pct": _pct(total_clean_windows_all_loaded, total_raw_windows),
            "overall_drop_rate_pct": _pct(overall_drop_windows, total_raw_windows),
        },
        "sqi_flag_breakdown": flag_breakdown,
        "critical_bias_audit": {
            "vasopressor_state": {
                "vaso_active_true": _bias_entry("vaso_active_true"),
                "vaso_active_false": _bias_entry("vaso_active_false"),
            },
            "blood_pressure_regime_valid_map_ge_35": {
                "hypotensive_map_35_to_65": _bias_entry("hypotensive_map_35_to_65"),
                "normotensive_map_65_to_180": _bias_entry("normotensive_map_65_to_180"),
                "normotensive_map_ge_65_all": _bias_entry("normotensive_map_ge_65"),
            },
        },
        "cv_5fold_summary": {
            "n_splits": n_splits,
            "seed": cv_seed,
            "stratification": "(has_active_vaso_ge_5min, department)",
            "grouped_by": "subjectid",
            "zero_subject_leakage_verified": True,
            "folds": fold_summary_rows,
        },
        "skipped_missing_weight_vaso_cases": sorted(skipped_missing_weight_vaso_cases),
        "skipped_cases": skipped_cases,
    }

    with sqi_report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def print_sqi_audit_summary(report: Mapping[str, Any]) -> None:
    """Print a concise stdout summary of Phase 2 SQI filtering, bias audit, and 5-fold CV."""
    ov = report["overview"]
    fb = report["sqi_flag_breakdown"]
    ba_v = report["critical_bias_audit"]["vasopressor_state"]
    ba_bp = report["critical_bias_audit"]["blood_pressure_regime_valid_map_ge_35"]
    cv = report["cv_5fold_summary"]

    print("\n" + "=" * 80)
    print("PHASE 2 SQI AUDIT, BIAS CHECK & 5-FOLD CV SUMMARY")
    print("=" * 80)
    print(
        f"Cases loaded: {ov['total_cases_loaded']} | Kept: {ov['cases_kept']} "
        f"(unique subjects: {ov['unique_kept_subjects']}) | Skipped: {ov['cases_skipped']}"
    )
    print(
        f"Raw 10s windows: {ov['total_raw_windows']:,} | Clean exported: {ov['total_clean_windows_exported']:,} "
        f"| Overall pass: {ov['overall_pass_rate_pct']}% (drop: {ov['overall_drop_rate_pct']}%)"
    )

    print("\n--- SQI Rejection Breakdown (non-mutually-exclusive flags) ---")
    for name, stats in fb.items():
        print(f"  {name:<22}: {stats['rejected_windows']:>9,} ({stats['drop_rate_pct']}%)")

    print("\n--- Critical Bias Audit (SQI Pass Rate) ---")
    for label, d in [
        ("vaso_active=True", ba_v["vaso_active_true"]),
        ("vaso_active=False", ba_v["vaso_active_false"]),
        ("Hypotensive (35<=MAP<65)", ba_bp["hypotensive_map_35_to_65"]),
        ("Normotensive (65<=MAP<=180)", ba_bp["normotensive_map_65_to_180"]),
    ]:
        print(
            f"  {label:<28}: {d['clean_windows']:>8,} / {d['raw_windows']:>8,} "
            f"({d['pass_rate_pct']}%)"
        )

    print("\n--- 5-Fold Subject-Grouped CV Summary (Zero Subject Leakage Verified) ---")
    print(f"  {'Fold':>4} {'Cases':>7} {'Subjects':>10} {'ActiveVasoSubj':>16} {'CleanWin':>12} {'VasoWin':>10}")
    print("  " + "-" * 64)
    for row in cv["folds"]:
        print(
            f"  {row['fold']:>4} {row['cases']:>7} {row['unique_subjects']:>10} "
            f"{row['active_vaso_subjects']:>16} {row['clean_windows']:>12,} {row['vaso_active_windows']:>10,}"
        )
    print("=" * 80 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Phase 2 processed dataset, 5-fold CV splits, and SQI bias audit."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "phase2.yaml"),
        help="Path to phase2.yaml configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]

    cohort_shards_dir = REPO_ROOT / paths["cohort_shards_dir"]
    processed_shards_dir = REPO_ROOT / paths["processed_shards_dir"]
    windows_index_path = REPO_ROOT / paths["windows_index_parquet"]
    sqi_report_path = REPO_ROOT / paths["sqi_report_json"]

    shard_paths = sorted(cohort_shards_dir.glob("case_*.npz"))
    if not shard_paths:
        raise FileNotFoundError(
            f"No cached cohort shards found in {cohort_shards_dir}. Run scripts/03_cache_cohort.py first."
        )

    print(f"Processing {len(shard_paths)} cached shards from {cohort_shards_dir} ...")
    report = build_processed_dataset_from_shards(
        shard_paths=shard_paths,
        processed_shards_dir=processed_shards_dir,
        windows_index_path=windows_index_path,
        sqi_report_path=sqi_report_path,
        config=config,
        repo_root=REPO_ROOT,
    )
    print_sqi_audit_summary(report)
    print(f"Saved windows index to : {windows_index_path}")
    print(f"Saved SQI audit JSON to: {sqi_report_path}")


if __name__ == "__main__":
    main()
