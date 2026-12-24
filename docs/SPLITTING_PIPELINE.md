# Splitting Pipeline Specification (`src/splits.py`)

**Scope:** All 9 Pneuma subsets using deduplicated, strictly sorted manifests (`data/dedup/airbus_dedup_manifest.parquet`, `data/dedup/boeing_dedup_manifest.parquet`) totaling **71,752 clean flights / 929,256,824 rows** (`0` within-subset `N ∩ F` overlaps, `0` within-subset duplicates).

---

## 1. Design Principles
1. **Flight-level integrity:** Every flight stays intact as a single row group / chronological time series. No flight is ever split mid-flight between Train, Val, and Test.
2. **Production arrival order:** Splits follow `flight_ordinal` chronologically so models are tested strictly on future, unseen flights.
3. **Label-latency protection (Embargo):** Between Train/Val and Val/Test boundaries, apply an embargo gap:
   $$\Delta_{\text{emb}} = \max(50, \lceil 0.01 \cdot N_{\text{clean}} \rceil)$$
   (yields **`64–97` ordinals** across subsets).
4. **Zero physical-trace leakage:** Assert `train_fps ∩ test_fps == ∅` and `train_fps ∩ val_fps == ∅` using `content_fingerprint` for every subset. Multi-subset training / cross-aircraft transfer must group strictly by `content_fingerprint`.
5. **Natural prevalence evaluation:** Never rebalance Val or Test to 50/50. Report natural-prevalence `P@R10`, `AUPRC`, `Lift = AUPRC / π`, `VUS-PR`, and `FA / 100 flight-hours`.

---

## 2. Subset-Specific Split Strategy Matrix

| Subset | Clean N | Embargo | Strategy | Train | Val | Test | Late Normal Holdout | Contemp. N Audit | Dur. Match |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `320-DIFF` | 7,259 | 73 | Purged Global Chronological `70/10/20` | 5,081 (15.2%) | 653 (15.2%) | 1,379 (12.7%) | — | 1,419 | — |
| `320-HPV` | 8,681 | 87 | 3-Fold Expanding Walk-Forward + LateN | 5,955 (40.2%) | *3 folds* | 1,402 (7.3%) | 1,150 | 1,456 | — |
| `320-LOW` | 7,403 | 75 | Purged Global Chronological `70/10/20` | 5,182 (5.4%) | 665 (26.2%) | 1,406 (41.8%) | — | 624 | — |
| `320-PRV` | 8,041 | 81 | Purged Global Chronological `70/10/20` | 5,628 (22.0%) | 723 (32.9%) | 1,528 (21.9%) | — | 1,352 | — |
| `320-WEAV` | 7,502 | 76 | Purged Global Chronological `70/10/20` | 5,251 (6.9%) | 674 (45.5%) | 1,425 (32.7%) | — | 1,175 | — |
| `321-DIFF` | 8,894 | 89 | 3-Fold Expanding Walk-Forward + LateN | 3,447 (21.8%) | *3 folds* | 773 (38.9%) | 4,496 | 881 | — |
| `321-WEAV` | 7,984 | 80 | Purged Global Chronological `70/10/20` | 5,588 (15.7%) | 719 (13.6%) | 1,517 (20.4%) | — | 1,403 | — |
| `777-PRSOV` | 6,387 | 64 | Purged Global Chronological `70/10/20` | 4,470 (14.0%) | 575 (12.0%) | 1,214 (8.2%) | — | 376 | 200 |
| `787-CAC` | 9,601 | 97 | Purged Global Chronological `70/10/20` | 6,720 (22.3%) | 863 (24.1%) | 1,824 (36.0%) | — | 1,302 | — |

### 2.1 Purged Global Chronological `70/10/20` (7 Subsets)
- Sort flights strictly by `flight_ordinal`.
- `train`: `[0 : 0.70*N)`
- `embargo`: `[0.70*N : 0.70*N + Δ_emb)`
- `val`: `[0.70*N + Δ_emb : 0.80*N)`
- `embargo`: `[0.80*N : 0.80*N + Δ_emb)`
- `test`: `[0.80*N + Δ_emb : N)`

### 2.2 3-Fold Expanding-Window Purged Walk-Forward CV (2 Early-Fault Subsets)
- Applies to `321-DIFF` (faults end at `ordinal = 4309`) and `320-HPV` (faults end at `ordinal = 7444`).
- Restrict active era to `flight_ordinal <= max_fault_ordinal`.
- Create 3 expanding folds (`wf_fold_0`, `wf_fold_1`, `wf_fold_2`) with boundary cuts at `40% / 60% / 80% / 100%` of the active era, purging `Δ_emb` ordinals between train and val.
- Assign `split = "embargo"` to flights in `(max_fault_ordinal, max_fault_ordinal + Δ_emb]` (no orphaned `"unused"` rows).
- Assign `split = "late_normal_holdout"` to all flights with `flight_ordinal > max_fault_ordinal + Δ_emb` (normal-only tail used exclusively for out-of-time `FA / 100 FH`).
- Primary convenience `split` maps `wf_fold_2` (`val` → `test`).
- Disjoint `content_fingerprint` assertions run across `train`, `val`, `test`, `late_normal_holdout`, and every `wf_fold_*`.

---

## 3. Confounder Audit Flags
- **`audit_contemp_normal` (All 9 subsets):** Flags normal flights **strictly within `target_split` (`test`)** within `±250` ordinals of any `test` fault flight (zero leakage from `train`/`val`/`embargo`/`late_normal_holdout`).
- **`audit_duration_matched` (`777-PRSOV`):** Greedy 1:1 duration-caliper matched slice (`±900 s` / `±15 min`) inside `test` to control for the `+219 min` long-haul fault duration confounder.

---

## 4. Outputs & Verification
- Per-subset manifests: `data/splits/<subset>_splits.parquet`
- Aggregate summary: `data/splits/splits_summary.json`
- Run: `python -m src.splits`
- Tests: `pytest tests/test_splits.py`
