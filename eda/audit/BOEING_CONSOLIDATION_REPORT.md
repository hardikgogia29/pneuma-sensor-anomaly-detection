# Boeing Consolidation & Flight-ID Audit Report (`777-PRSOV` + `787-CAC`)

**Script:** [consolidate_boeing.py](file:///c:/Sensor%20Anomalies/src/consolidate_boeing.py)  
**Audit JSON:** [boeing_consolidation_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/boeing_consolidation_audit.json)  
**Total Wall-Clock Runtime:** `624.23 s`

## 1. Flight-ID & Content-Fingerprint Overlap Audit

| Check | `777-PRSOV` (`B777`) | `787-CAC` (`B787`) |
| :--- | ---: | ---: |
| Shards scanned | 12 | 12 |
| Total flights (`normal` + `fault_warning`) | 6,400 (`5,600` + `800`) | 12,339 (`9,153` + `3,186`) |
| Total rows | 183,164,597 | 240,849,480 |
| Fault prevalence | 12.50% | 25.82% |
| `flight_ordinal` range (contiguous `1..N`) | `1..6400` (`True`) | `1..12339` (`True`) |
| Normal `flight_ordinal` min..max | `5..6383` | `1..12334` |
| Fault `flight_ordinal` min..max | `1..6400` | `2006..12339` |
| **Within-subset `flight_id` overlap (`N ∩ F`)** | **0** | **0** |
| **Within-subset duplicate `flight_id`s** | **0** (N=0, F=0) | **0** (N=0, F=0) |
| **Within-subset `content_fingerprint` overlap (`N ∩ F`)** | **0** | **304** |
| Within-class duplicate `content_fingerprint`s | N=13, F=0 | N=1563, F=445 |
| Multi-flight / multi-label / label-mismatch RGs | 0 / 0 / 0 | 0 / 0 / 0 |
| `col_0` non-null RGs (stats / full pass) | 0 / 0 | 0 / 0 |

### Cross-Subset Overlap (`777-PRSOV` ∩ `787-CAC`)
- **Cross-subset `content_fingerprint` overlap:** `0`
- **Cross-subset `temporal_fingerprint` overlap (`num_rows` + `time` + `flight_phase`):** `0`

## 2. Consolidated Sorted Parquet Outputs & Verification

| Artifact | Flights (Row Groups) | Rows | Columns | Size (GiB / GB) | Strict `flight_ordinal` | `col_0` Dropped | Zero Dropped Flights |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `boeing_777_sorted.parquet` | 6,400 | 183,164,597 | 13 | 1.4185 GiB (1.5231 GB) | PASS | PASS | PASS |
| `boeing_787_sorted.parquet` | 12,339 | 240,849,480 | 25 | 8.8871 GiB (9.5424 GB) | PASS | PASS | PASS |
| `boeing_flight_manifest.parquet` | — | 18,739 | 13 | 0.88 MiB | — | — | PASS |

### Key Structural Notes
- Both `777-PRSOV` (`sample_000001..sample_006400`) and `787-CAC` (`sample_000001..sample_012339`) partition a single contiguous ordinal pool across `normal` (`label=0`) and `fault_warning` (`label=1`) with **zero `flight_id` overlap** and **zero duplicate `flight_id`s**.
- **CRITICAL `787-CAC` Physical-Trace Leakage Finding:** Although `flight_id`s are disjoint, `content_fingerprint` auditing reveals **`304` physical traces appearing in BOTH `normal` (`label=0`) and `fault_warning` (`label=1`)** (`304/304` confirmed `exact_full_trace_match=True` across all 22 sensor/time/phase columns, affecting **345 normal + 344 fault_warning = 689 flights** with contradictory labels). Overall, `787-CAC` has only **`9,905` unique physical traces across `12,339` flights** (`2,434` excess duplicates: `1,670` excess within normal, `460` excess within fault_warning, and `304` crossing `N ∩ F`).
- **`777-PRSOV` Physical-Trace Integrity:** **`0`** `normal ∩ fault_warning` fingerprint overlaps and **`0`** within-fault duplicates, with **`13` within-normal duplicate pairs** (`13/13` confirmed `exact_full_trace_match=True`), yielding **`6,387` unique physical traces across `6,400` flights**.
- Note on `787-CAC` ordinal clustering: `fault_warning` flights begin at `flight_ordinal = 2006` (`sample_002006`), so `flight_ordinal < 2006` is 100% normal.
- Consolidated files preserve `1 row group = 1 flight`, sorted strictly by `(flight_ordinal, time)` with `col_0` dropped, `flight_ordinal` (`int32`) appended, and Zstd level-3 compression.
