# Vasopressor-Aware Continuous Blood Pressure Tracking & PPG-Decoupling Detection (VitalDB)

## Phase 1 Scope

Phase 1 covers **repository scaffolding, VitalDB metadata/track auditing, anti-aliased 20-case pilot caching, and offline unit tests** (no SQI filtering or model training yet).

- **No invented track names:** All NIBP (`Solar8000/NIBP_*`) and vasoactive/anaesthetic pump tracks are discovered dynamically from VitalDB's `/trks` index.
- **Anti-aliased resampling:** Core waveforms (`SNUADC/ECG_II`, `SNUADC/PLETH`, `SNUADC/ART`) are downloaded at native `500 Hz` (`interval=1/500`) and downsampled to `125 Hz` via zero-phase Butterworth low-pass filtering (`sosfiltfilt`, 8th-order, 50 Hz cutoff) independently per contiguous finite segment so NaN gaps never bleed or ring.
- **Exact timeline alignment:** Waveforms (`125 Hz`) and matching drug/NIBP tracks (`1 Hz`) are extracted from a single `vitaldb.VitalFile` instance so `t = 0` is identical across streams, preserving raw units and patient `weight`.

## Repository Structure

```text
configs/phase1.yaml          # URLs, paths, track discovery keywords, resampling & pilot settings
src/vitaldb_utils.py         # Track discovery, NaN-safe anti-aliased resampling, alignment, cohort selection, I/O, plotting
scripts/01_audit_vitaldb.py  # Downloads & caches /cases + /trks, audits tracks/cohorts -> artifacts/phase1_audit.json
scripts/02_cache_pilot.py    # Caches 20-case pilot shards (10 active NEPI/PHEN + 10 control, unique subjectids) + 4 plots
tests/test_phase1_offline.py # Offline pytest suite for anti-aliasing, NaN isolation, alignment, and cohort uniqueness
requirements.txt             # Python dependencies
```

## Quickstart on Google Colab

```python
# 1. Clone or mount your repo in Google Drive (optional persistence across sessions)
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/Neural_Network_Study  # or your cloned repo path

# 2. Install dependencies
!pip install -q -r requirements.txt

# 3. Verify offline signal-processing & cohort-selection tests
!pytest -v

# 4. Run Step 1: Metadata & track audit (caches data/meta/cases.csv & trks.csv)
!python scripts/01_audit_vitaldb.py --config configs/phase1.yaml

# 5. Inspect discovered tracks & cohort counts
!cat artifacts/phase1_audit.json | head -n 80

# 6. Run Step 2: Cache deterministic 20-case pilot (seed=42) & generate 4 diagnostic plots
!python scripts/02_cache_pilot.py --config configs/phase1.yaml
```

## Outputs

- `data/meta/cases.csv`, `data/meta/trks.csv` — cached VitalDB metadata tables
- `artifacts/phase1_audit.json` — exact discovered tracks, cohort counts, and department/optype distributions
- `data/pilot_shards/case_{caseid}.npz` — compressed pilot shards (`ecg`, `pleth`, `art` float32 @ 125 Hz; `drugs` & `nibp` @ 1 Hz; patient metadata)
- `artifacts/pilot_cache_report.json` — per-case duration, % NaN, non-zero drug rate summary, and ART MAP percentiles
- `artifacts/pilot_plots/case_{caseid}_{group}.png` — 4 diagnostic plots (2 vasopressor, 2 control)
