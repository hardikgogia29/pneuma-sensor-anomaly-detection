# Airbus Data Consolidation & Flight-ID / Content-Overlap Audit Report

**Generated:** 2026-12-24 00:48:59 UTC  
**Script:** [consolidate_airbus.py](file:///c:/Sensor%20Anomalies/src/consolidate_airbus.py)  
**Machine-Readable Audit:** [airbus_consolidation_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/airbus_consolidation_audit.json)  
**Master Manifest:** [airbus_flight_manifest.parquet](file:///c:/Sensor%20Anomalies/data/consolidated/airbus_flight_manifest.parquet)

---

## 1. Executive Summary & Consolidation Verification

- **Input Scanned:** `84` shards across 7 Airbus subsets (`A320`: 5 subsets, `A321`: 2 subsets), **`55,894` flights** (`563,857,739` rows).
- **Distinct Physical Flights (`content_fingerprint`):** **`36,910`** unique physical flight signatures out of `55,894` total rows (`A320`: `19,998` / `38,948`; `A321`: `16,912` / `16,946`).
- **Structural Integrity:** multi-flight RGs = `0`, mixed-label RGs = `0`, unsorted-time RGs = `0`, `col_0` non-null RGs = `0`.
- **Full-Sensor Verification of Fingerprint Matches:** `75/75` sampled fingerprint-matched pairs verified **100% element-wise identical** across all 19 sensor/time columns (`0` mismatches).
- **Total Runtime:** `621.80s` (Pass 1 scan: `19.82s`, Pass 2 write: `592.63s`, Pass 3 verify: `2.66s`).

### Consolidated Outputs

| Output File | Flights (RGs) | Total Rows | Size (GiB) | Columns | `col_0` Dropped | Edge RGs Sorted & Pure |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `airbus_a320_sorted.parquet` | 38,948 (match=True) | 392,341,332 (match=True) | 3.636 | 22 | True | True |
| `airbus_a321_sorted.parquet` | 16,946 (match=True) | 171,516,407 (match=True) | 1.797 | 22 | True | True |
| `airbus_flight_manifest.parquet` | 55,894 rows | — | 1.45 MiB | 13 | — | True |

---

## 2. Within-Subset Inventory & Overlap Audit

| Subset | Aircraft | Flights (N / F) | Rows | N∩F `flight_id` | Dup `flight_id` (N / F) | N∩F Physical FP (Unique / N / F) | Within-Class Dup FP (N / F) |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `320-DIFF` | A320 | 7,259 (6,186 / 1,073) | 77,298,996 | 0 | 0 / 0 | 0 (0 N / 0 F) | 0 / 0 |
| `320-HPV` | A320 | 8,681 (6,186 / 2,495) | 92,708,388 | 0 | 0 / 0 | 0 (0 N / 0 F) | 0 / 0 |
| `320-LOW` | A320 | 7,417 (6,300 / 1,117) | 68,164,184 | 0 | 0 / 0 | 0 (0 N / 0 F) | 14 / 0 |
| `320-PRV` | A320 | 8,041 (6,186 / 1,855) | 84,924,388 | 0 | 0 / 0 | 0 (0 N / 0 F) | 0 / 0 |
| `320-WEAV` | A320 | 7,550 (6,300 / 1,250) | 69,245,376 | 0 | 0 / 0 | 0 (0 N / 0 F) | 14 / 34 |
| `321-DIFF` | A321 | 8,894 (7,797 / 1,097) | 98,791,139 | 0 | 0 / 0 | 0 (0 N / 0 F) | 0 / 0 |
| `321-WEAV` | A321 | 8,052 (6,700 / 1,352) | 72,725,268 | 0 | 0 / 0 | 34 (34 N / 34 F) | 0 / 0 |

---

## 3. Cross-Subset Physical Fingerprint Overlap Audit

- **Global Cross-Label Contradictory Physical Fingerprints (Normal in one subset, Fault Warning in another):** **`34`** unique physical flights (spanning **`68`** total subset-flight rows).

### 3.1 Non-Empty Pairwise Cross-Subset Overlaps

| Subset A | Subset B | Shared Unique FPs | N↔N | F↔F | N(A)↔F(B) | F(A)↔N(B) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `320-DIFF` | `320-HPV` | 6,186 | 6,186 | 0 | 0 | 0 |
| `320-DIFF` | `320-PRV` | 6,216 | 6,186 | 30 | 0 | 0 |
| `320-HPV` | `320-PRV` | 6,386 | 6,186 | 200 | 0 | 0 |
| `320-LOW` | `320-WEAV` | 6,286 | 6,286 | 0 | 0 | 0 |

---

## 4. Boundary Row-Group Sort Verification (First 3 & Last 3 RGs)

### `airbus_a320_sorted.parquet`

| Position | `rg_idx` | `subset` | `flight_id` | `flight_ordinal` | `label` | `num_rows` | Pure & Time-Sorted |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :---: |
| First 3 | 0 | `320-DIFF` | `sample_000001` | 1 | 1 | 11,288 | True |
| First 3 | 1 | `320-DIFF` | `sample_000002` | 2 | 1 | 8,376 | True |
| First 3 | 2 | `320-DIFF` | `sample_000003` | 3 | 1 | 9,744 | True |
| Last 3 | 38,945 | `320-WEAV` | `sample_007548` | 7,548 | 0 | 11,764 | True |
| Last 3 | 38,946 | `320-WEAV` | `sample_007549` | 7,549 | 0 | 6,688 | True |
| Last 3 | 38,947 | `320-WEAV` | `sample_007550` | 7,550 | 0 | 7,324 | True |

### `airbus_a321_sorted.parquet`

| Position | `rg_idx` | `subset` | `flight_id` | `flight_ordinal` | `label` | `num_rows` | Pure & Time-Sorted |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :---: |
| First 3 | 0 | `321-DIFF` | `sample_000001` | 1 | 1 | 10,492 | True |
| First 3 | 1 | `321-DIFF` | `sample_000002` | 2 | 1 | 18,540 | True |
| First 3 | 2 | `321-DIFF` | `sample_000003` | 3 | 1 | 8,140 | True |
| Last 3 | 16,943 | `321-WEAV` | `sample_008050` | 8,050 | 0 | 3,656 | True |
| Last 3 | 16,944 | `321-WEAV` | `sample_008051` | 8,051 | 0 | 12,564 | True |
| Last 3 | 16,945 | `321-WEAV` | `sample_008052` | 8,052 | 0 | 8,912 | True |
