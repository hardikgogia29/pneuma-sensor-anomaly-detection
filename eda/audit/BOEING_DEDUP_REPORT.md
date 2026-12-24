# Boeing Deduplication & Leakage-Removal Report (`777-PRSOV` + `787-CAC`)

**Script:** [dedup_boeing.py](file:///c:/Sensor%20Anomalies/src/dedup_boeing.py)  
**Audit JSON:** [boeing_dedup_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/boeing_dedup_audit.json)  
**Total Wall-Clock Runtime:** `394.87 s`

## 1. Before vs. After Counts & Conservation Math

| Metric | `777-PRSOV` (`B777`) | `787-CAC` (`B787`) |
| :--- | ---: | ---: |
| Original flights (`N` / `F` / Total) | 5,600 / 800 / **6,400** | 9,153 / 3,186 / **12,339** |
| Original rows | 183,164,597 | 240,849,480 |
| Dropped `N ∩ F` contradictory flights (`N` / `F` / Total) | 0 / 0 / **0** | 345 / 344 / **689** (304 fps) |
| Dropped `N ∩ F` rows | 0 | 14,980,720 |
| Dropped within-class duplicates (`N` / `F` / Total) | 13 / 0 / **13** | 1,629 / 420 / **2,049** |
| Dropped within-class duplicate rows | 421,148 | 42,042,672 |
| **Clean kept flights (`N` / `F` / Total)** | 5,587 / 800 / **6,387** | 7,179 / 2,422 / **9,601** |
| **Clean kept rows** | **182,743,449** | **183,826,088** |
| Clean fault prevalence | 12.53% | 25.23% |
| Full-trace equality verified on dropped groups | 13/13 pairs | 2434/2434 pairs |

## 2. Verified Clean Dedup Outputs (`pq.ParquetFile`)

| File | Flights (RGs) | Rows | Size (GiB / GB) | `N ∩ F` FPs | Dup FPs | Strict `flight_ordinal` | `kept + dropped == orig` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `boeing_777_dedup.parquet` | 6,387 | 182,743,449 | 1.4152 GiB (1.5196 GB) | 0 | 0 | PASS | PASS |
| `boeing_787_dedup.parquet` | 9,601 | 183,826,088 | 6.8743 GiB (7.3812 GB) | 0 | 0 | PASS | PASS |
| `boeing_dedup_manifest.parquet` | — | 15,988 | 0.91 MiB | — | — | — | PASS |
