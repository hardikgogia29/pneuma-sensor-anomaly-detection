# Airbus A320 & A321 Deduplication & Verification Report

**Generated:** 2026-12-24 01:13:23 UTC  
**Script:** [dedup_airbus.py](file:///c:/Sensor%20Anomalies/src/dedup_airbus.py)  
**Machine-Readable Audit:** [airbus_dedup_audit.json](file:///c:/Sensor%20Anomalies/eda/audit/airbus_dedup_audit.json)  
**Dedup Manifest:** [airbus_dedup_manifest.parquet](file:///c:/Sensor%20Anomalies/data/dedup/airbus_dedup_manifest.parquet)

---

## 1. Executive Summary & Exact Math Verification

- **Flights Math (`kept + dropped == original`):** `55,764 + 130 = 55,894` (original = `55,894`, match = `True`)
- **Rows Math (`kept + dropped == original`):** `562,687,287 + 1,170,452 = 563,857,739` (original = `563,857,739`, match = `True`)
- **Dropped Breakdown:** `68` contradictory `N ∩ F` flights (`321-WEAV`: `34` normal + `34` fault) + `62` within-class duplicate flights (`320-LOW` N: `14`, `320-WEAV` N: `14`, `320-WEAV` F: `34`).
- **Post-Dedup Leakage Checks (Directly Verified on Both Output Parquet Files):**
  - Within-subset `N ∩ F` physical fingerprint overlaps: **`0`**
  - Within-subset duplicate physical fingerprints: **`0`**
  - Sort order violations `(subset, flight_ordinal)`: **`0`** | Unsorted-time RGs: **`0`**
- **Runtime:** `538.11s` (Stream write: `482.26s`, Full-file verification: `54.11s`).

### Output Files

| Output File | Flights (RGs) | Total Rows | Size (GiB) | `N∩F` FP Overlaps | Dup FPs | Sort Violations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `airbus_a320_dedup.parquet` | 38,886 (match=True) | 391,711,016 (match=True) | 3.631 | 0 | 0 | 0 |
| `airbus_a321_dedup.parquet` | 16,878 (match=True) | 170,976,271 (match=True) | 1.790 | 0 | 0 | 0 |
| `airbus_dedup_manifest.parquet` | 55,764 rows | — | 1.63 MiB | 0 | 0 | False |

---

## 2. Per-Subset Before / After Counts

| Subset | Orig Flights (N / F) | Dropped (Reason) | Kept Flights (N / F) | Orig Rows | Kept Rows | Post-Dedup `N∩F` / Dup FPs |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `320-DIFF` | 7,259 (6,186 / 1,073) | 0 | 7,259 (6,186 / 1,073) | 77,298,996 | 77,298,996 | 0 / 0 |
| `320-HPV` | 8,681 (6,186 / 2,495) | 0 | 8,681 (6,186 / 2,495) | 92,708,388 | 92,708,388 | 0 / 0 |
| `320-LOW` | 7,417 (6,300 / 1,117) | 14 (dup) | 7,403 (6,286 / 1,117) | 68,164,184 | 68,000,764 | 0 / 0 |
| `320-PRV` | 8,041 (6,186 / 1,855) | 0 | 8,041 (6,186 / 1,855) | 84,924,388 | 84,924,388 | 0 / 0 |
| `320-WEAV` | 7,550 (6,300 / 1,250) | 48 (dup) | 7,502 (6,286 / 1,216) | 69,245,376 | 68,778,480 | 0 / 0 |
| `321-DIFF` | 8,894 (7,797 / 1,097) | 0 | 8,894 (7,797 / 1,097) | 98,791,139 | 98,791,139 | 0 / 0 |
| `321-WEAV` | 8,052 (6,700 / 1,352) | 68 (N∩F) | 7,984 (6,666 / 1,318) | 72,725,268 | 72,185,132 | 0 / 0 |

---

## 3. Cross-Subset Shared Physical Fingerprints Preserved in Dedup Manifest

| Subset A | Subset B | Shared Unique FPs | N↔N | F↔F | N↔F |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `320-DIFF` | `320-HPV` | 6,186 | 6,186 | 0 | 0 |
| `320-DIFF` | `320-PRV` | 6,216 | 6,186 | 30 | 0 |
| `320-HPV` | `320-PRV` | 6,386 | 6,186 | 200 | 0 |
| `320-LOW` | `320-WEAV` | 6,286 | 6,286 | 0 | 0 |

---

## 4. Drop Log Summary (All 130 Dropped Flights Logged in JSON)

- Total logged drop entries: `130` (`321-WEAV`: `68`, `320-WEAV`: `48`, `320-LOW`: `14`).
- First 10 drop log entries:

| `subset` | `flight_id` | `label` | `num_rows` | `drop_reason` | `kept_flight_id` | `content_fingerprint` |
| :--- | :--- | :---: | ---: | :--- | :--- | :--- |
| `320-LOW` | `sample_006850` | 0 | 14,384 | `within_class_duplicate_trace` | `sample_006849` | `9338957c8968281579ba376d85338fdd` |
| `320-LOW` | `sample_006852` | 0 | 10,820 | `within_class_duplicate_trace` | `sample_006851` | `e779f91b2435b910898d7dd55f8f0e1d` |
| `320-LOW` | `sample_006854` | 0 | 6,780 | `within_class_duplicate_trace` | `sample_006853` | `83dccb67ff1605a9943d9beda63a93bd` |
| `320-LOW` | `sample_006856` | 0 | 9,444 | `within_class_duplicate_trace` | `sample_006855` | `4969d0f4bd5d523760df35564b0b73f9` |
| `320-LOW` | `sample_006867` | 0 | 15,056 | `within_class_duplicate_trace` | `sample_006866` | `a577c94a8e2d436de2c36916b0744408` |
| `320-LOW` | `sample_006870` | 0 | 17,748 | `within_class_duplicate_trace` | `sample_006869` | `37d9e3e81ca9a6e269a914a4e68a975d` |
| `320-LOW` | `sample_006874` | 0 | 10,228 | `within_class_duplicate_trace` | `sample_006873` | `bdfb739afdae2382b229648088696eec` |
| `320-LOW` | `sample_006885` | 0 | 9,776 | `within_class_duplicate_trace` | `sample_006884` | `4be66c512e33266f7ddd3f419f49a8dc` |
| `320-LOW` | `sample_006888` | 0 | 14,296 | `within_class_duplicate_trace` | `sample_006887` | `469823d4d48b80c54c76b2e6a7993476` |
| `320-LOW` | `sample_006891` | 0 | 10,372 | `within_class_duplicate_trace` | `sample_006890` | `d4084dffd40b14a87877a89b575ef3d9` |