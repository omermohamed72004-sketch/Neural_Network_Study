#!/usr/bin/env python3
"""Phase 1 — Script 01: VitalDB Metadata & Track Audit.

Downloads and caches VitalDB /cases and /trks CSVs in data/meta/, dynamically
discovers all core waveform, NIBP, and vasoactive/anaesthetic pump tracks
(without inventing or assuming track names), computes cohort counts and
clinical distributions, writes artifacts/phase1_audit.json, and prints a
concise stdout summary table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vitaldb_utils import (
    discover_tracks,
    get_core_waveform_caseids,
    load_config,
    load_or_fetch_metadata,
)


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    """Return sorted descending value counts with missing values labeled '<MISSING>'."""
    filled = series.fillna("<MISSING>").astype(str)
    counts = filled.value_counts(dropna=False)
    return {str(k): int(v) for k, v in counts.items()}


def run_audit_from_dataframes(
    cases_df: pd.DataFrame,
    trks_df: pd.DataFrame,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute the full Phase 1 metadata and track audit dictionary."""
    discovered = discover_tracks(trks_df, config)
    core_map = discovered["core_tracks"]
    core_list = [core_map["ecg"], core_map["pleth"], core_map["art"]]

    total_cases = int(cases_df["caseid"].nunique())
    total_unique_subjects = int(cases_df["subjectid"].dropna().nunique())

    # (a) & (b) Cases with all 3 core waveforms (ECG_II, PLETH, ART)
    core_caseids = get_core_waveform_caseids(trks_df, core_list)
    core_cases_df = cases_df[cases_df["caseid"].isin(core_caseids)].drop_duplicates(
        subset=["caseid"]
    )
    n_core_cases = int(len(core_caseids))
    n_core_cases_in_meta = int(len(core_cases_df))
    n_core_unique_subjects = int(core_cases_df["subjectid"].dropna().nunique())

    # Restrict trks to core-waveform cases for exact conditional breakdowns
    core_trks_df = trks_df[trks_df["caseid"].isin(core_caseids)][
        ["caseid", "tname"]
    ].drop_duplicates()
    core_track_counts_series = core_trks_df.groupby("tname")["caseid"].nunique()
    all_track_counts_series = (
        trks_df[["caseid", "tname"]].drop_duplicates().groupby("tname")["caseid"].nunique()
    )

    def _per_track_breakdown(track_names: list[str]) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for tname in track_names:
            out[tname] = {
                "all_cases": int(all_track_counts_series.get(tname, 0)),
                "core_waveform_cases": int(core_track_counts_series.get(tname, 0)),
            }
        # Sort by core_waveform_cases descending, then track name ascending
        return dict(
            sorted(
                out.items(),
                key=lambda kv: (-kv[1]["core_waveform_cases"], kv[0]),
            )
        )

    nibp_tracks = discovered["nibp_tracks"]
    vaso_tracks = discovered["vasopressor_tracks"]
    pilot_vaso_tracks = discovered["pilot_vasopressor_tracks"]
    all_drug_tracks = discovered["all_drug_and_pump_tracks"]

    def _cases_with_any(df_trks: pd.DataFrame, tracks: list[str]) -> set[int]:
        if not tracks:
            return set()
        return set(int(c) for c in df_trks[df_trks["tname"].isin(tracks)]["caseid"].unique())

    core_with_any_nibp = _cases_with_any(core_trks_df, nibp_tracks)
    core_with_any_vaso = _cases_with_any(core_trks_df, vaso_tracks)
    core_with_pilot_vaso = _cases_with_any(core_trks_df, pilot_vaso_tracks)
    core_with_any_drug_or_pump = _cases_with_any(core_trks_df, all_drug_tracks)
    core_control_no_vaso = core_caseids - core_with_any_vaso

    all_with_any_vaso = _cases_with_any(trks_df, vaso_tracks)

    # (d) Department and optype distributions among vasopressor-positive cases
    core_vaso_cases_df = cases_df[cases_df["caseid"].isin(core_with_any_vaso)].drop_duplicates(
        subset=["caseid"]
    )
    all_vaso_cases_df = cases_df[cases_df["caseid"].isin(all_with_any_vaso)].drop_duplicates(
        subset=["caseid"]
    )

    core_pilot_vaso_cases_df = cases_df[
        cases_df["caseid"].isin(core_with_pilot_vaso)
    ].drop_duplicates(subset=["caseid"])
    core_control_cases_df = cases_df[
        cases_df["caseid"].isin(core_control_no_vaso)
    ].drop_duplicates(subset=["caseid"])

    summary: dict[str, Any] = {
        "dataset_overview": {
            "total_cases_in_cases_csv": total_cases,
            "total_unique_subjects_in_cases_csv": total_unique_subjects,
            "total_track_rows_in_trks_csv": int(len(trks_df)),
            "total_unique_track_names": discovered["total_unique_tracks"],
        },
        "discovered_tracks": {
            "core_waveforms": discovered["core_tracks"],
            "core_waveforms_present": discovered["core_tracks_present"],
            "nibp_tracks": nibp_tracks,
            "vasopressor_tracks": vaso_tracks,
            "pilot_vasopressor_tracks_nepi_phen": pilot_vaso_tracks,
            "anaesthetic_tracks": discovered["anaesthetic_tracks"],
            "pump_tracks": discovered["pump_tracks"],
            "all_drug_and_pump_tracks": all_drug_tracks,
            "per_keyword_matches": discovered["per_keyword_matches"],
        },
        "core_waveform_cohort": {
            "required_tracks": core_list,
            "total_cases": n_core_cases,
            "cases_with_clinical_metadata": n_core_cases_in_meta,
            "unique_subjectids": n_core_unique_subjects,
            "with_any_nibp_cases": len(core_with_any_nibp),
            "with_any_vasopressor_cases": len(core_with_any_vaso),
            "with_any_vasopressor_unique_subjectids": int(
                core_vaso_cases_df["subjectid"].dropna().nunique()
            ),
            "with_nepi_or_phen_cases": len(core_with_pilot_vaso),
            "with_nepi_or_phen_unique_subjectids": int(
                core_pilot_vaso_cases_df["subjectid"].dropna().nunique()
            ),
            "with_any_drug_or_pump_cases": len(core_with_any_drug_or_pump),
            "control_no_vasopressor_cases": len(core_control_no_vaso),
            "control_no_vasopressor_unique_subjectids": int(
                core_control_cases_df["subjectid"].dropna().nunique()
            ),
        },
        "track_breakdowns": {
            "core_waveforms": _per_track_breakdown(core_list),
            "nibp": _per_track_breakdown(nibp_tracks),
            "vasopressor_tracks": _per_track_breakdown(vaso_tracks),
            "all_drug_and_pump_tracks": _per_track_breakdown(all_drug_tracks),
        },
        "vasopressor_positive_distributions": {
            "core_waveform_cohort": {
                "total_cases": int(len(core_vaso_cases_df)),
                "unique_subjectids": int(core_vaso_cases_df["subjectid"].dropna().nunique()),
                "department": (
                    _value_counts_dict(core_vaso_cases_df["department"])
                    if "department" in core_vaso_cases_df.columns
                    else {}
                ),
                "optype": (
                    _value_counts_dict(core_vaso_cases_df["optype"])
                    if "optype" in core_vaso_cases_df.columns
                    else {}
                ),
            },
            "all_vitaldb_cases": {
                "total_cases": int(len(all_vaso_cases_df)),
                "unique_subjectids": int(all_vaso_cases_df["subjectid"].dropna().nunique()),
                "department": (
                    _value_counts_dict(all_vaso_cases_df["department"])
                    if "department" in all_vaso_cases_df.columns
                    else {}
                ),
                "optype": (
                    _value_counts_dict(all_vaso_cases_df["optype"])
                    if "optype" in all_vaso_cases_df.columns
                    else {}
                ),
            },
        },
    }
    return summary


def print_audit_summary(summary: Mapping[str, Any]) -> None:
    """Print a concise, readable stdout summary table of the Phase 1 VitalDB audit."""
    ov = summary["dataset_overview"]
    core = summary["core_waveform_cohort"]
    tb = summary["track_breakdowns"]
    dists = summary["vasopressor_positive_distributions"]["core_waveform_cohort"]

    print("\n" + "=" * 78)
    print("PHASE 1 VITALDB METADATA & TRACK AUDIT SUMMARY")
    print("=" * 78)
    print(
        f"Total cases in /cases: {ov['total_cases_in_cases_csv']:,} "
        f"(unique subjects: {ov['total_unique_subjects_in_cases_csv']:,})"
    )
    print(
        f"Total track rows in /trks: {ov['total_track_rows_in_trks_csv']:,} "
        f"(unique track names: {ov['total_unique_track_names']:,})"
    )

    print("\n--- Core Waveform Cohort (SNUADC/ECG_II + SNUADC/PLETH + SNUADC/ART) ---")
    print(f"  Cases with all 3 core waveforms      : {core['total_cases']:,}")
    print(f"  Unique subjectids                    : {core['unique_subjectids']:,}")
    print(f"  + Any Solar8000/NIBP_* track         : {core['with_any_nibp_cases']:,}")
    print(
        f"  + Any vasopressor track              : {core['with_any_vasopressor_cases']:,} "
        f"(unique subjects: {core['with_any_vasopressor_unique_subjectids']:,})"
    )
    print(
        f"  + Any NEPI or PHEN track (pilot arm) : {core['with_nepi_or_phen_cases']:,} "
        f"(unique subjects: {core['with_nepi_or_phen_unique_subjectids']:,})"
    )
    print(
        f"  + Control (zero vasopressor tracks)  : {core['control_no_vasopressor_cases']:,} "
        f"(unique subjects: {core['control_no_vasopressor_unique_subjectids']:,})"
    )

    print("\n--- Discovered NIBP Tracks (Solar8000/NIBP_*) ---")
    print(f"  {'Track Name':<42} {'Core Cases':>12} {'All Cases':>12}")
    print("  " + "-" * 68)
    for tname, counts in tb["nibp"].items():
        print(f"  {tname:<42} {counts['core_waveform_cases']:>12,} {counts['all_cases']:>12,}")

    print("\n--- Discovered Vasopressor Tracks ---")
    print(f"  {'Track Name':<42} {'Core Cases':>12} {'All Cases':>12}")
    print("  " + "-" * 68)
    for tname, counts in tb["vasopressor_tracks"].items():
        print(f"  {tname:<42} {counts['core_waveform_cases']:>12,} {counts['all_cases']:>12,}")

    print(
        f"\n--- All Discovered Drug/Pump Tracks ({len(tb['all_drug_and_pump_tracks'])} total, "
        f"showing top 25 by core-waveform count) ---"
    )
    print(f"  {'Track Name':<42} {'Core Cases':>12} {'All Cases':>12}")
    print("  " + "-" * 68)
    for tname, counts in list(tb["all_drug_and_pump_tracks"].items())[:25]:
        print(f"  {tname:<42} {counts['core_waveform_cases']:>12,} {counts['all_cases']:>12,}")

    print("\n--- Vasopressor-Positive Core Cases: Surgical Department ---")
    for dept, cnt in dists["department"].items():
        print(f"  {dept:<42} {cnt:>8,}")

    print("\n--- Vasopressor-Positive Core Cases: Operation Type (optype) ---")
    for optype, cnt in dists["optype"].items():
        print(f"  {optype:<42} {cnt:>8,}")

    print("=" * 78 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit VitalDB metadata and track availability.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "phase1.yaml"),
        help="Path to phase1.yaml configuration file.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force redownload of /cases and /trks even if cached in data/meta/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    urls = config["vitaldb_urls"]
    paths = config["paths"]

    cases_csv = REPO_ROOT / paths["cases_csv"]
    trks_csv = REPO_ROOT / paths["trks_csv"]
    audit_json = REPO_ROOT / paths["audit_json"]

    cases_df, trks_df = load_or_fetch_metadata(
        cases_url=urls["cases"],
        trks_url=urls["trks"],
        cases_csv=cases_csv,
        trks_csv=trks_csv,
        force_refresh=args.refresh,
    )

    summary = run_audit_from_dataframes(cases_df, trks_df, config)

    audit_json.parent.mkdir(parents=True, exist_ok=True)
    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print_audit_summary(summary)
    print(f"Saved audit summary JSON to: {audit_json}")


if __name__ == "__main__":
    main()
