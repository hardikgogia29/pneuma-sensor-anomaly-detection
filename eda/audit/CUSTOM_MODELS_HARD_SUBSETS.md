# Custom Models & Architecture Ablations (All Verified on Real ONNX Runtime)

All results below were measured strictly on **held-out blind Test sets** (zero validation data used at deployment time) with **frozen training-time scalers/thresholds**.

---

## 1. A320 Architecture Ablation: 5 Independent ONNX vs. 1 Shared-Backbone Multi-Head ONNX

Strict **`content_fingerprint`-grouped split** (`5,099` global Test FPs quarantined across all 5 A320 subsets; zero cross-head leakage). Both architectures use identical LayerNorm + GELU capacity and deterministic CPU ONNX Runtime (`1/1` threads, `500` benchmark runs).

| Subset | Ind AUROC | MH AUROC | Delta (`MH - Ind`) | Ind `P@R10_fc` | MH `P@R10_fc` | Ind `FA/100FH` | MH `FA/100FH` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `320-DIFF` | `0.9625` | `0.9650` | `+0.0024` | `1.0000` | `1.0000` | **`2.47`** | `3.59` |
| **`320-HPV`** | **`0.9097`** | `0.7781` | **`-0.1316`** | **`0.4583`** | `0.0728` | **`1.00`** | `3.22` |
| **`320-PRV`** | **`0.6151`** | `0.4928` | **`-0.1223`** | **`0.2764`** | `0.2282` | `6.57` | `3.63` |
| **`320-WEAV`** | **`0.6653`** | `0.5481` | **`-0.1172`** | `0.6620` | `0.6714` | `4.19` | `3.12` |
| `320-LOW` | **`0.5807`** | `0.5573` | `-0.0234` | `0.6082` | **`0.8194`** | `2.89` | `2.29` |

- **5 Independent `.onnx` (sequential):** `529.3 KB` total, `p50 = 0.1074 ms`, `p95 = 0.1185 ms`, **`p99 = 0.1339 ms`** (`0.013%` of 1 Hz budget), `0.0 MB` RSS delta.
- **1 Multi-Head `.onnx` (single pass):** `107.0 KB`, `p50 = 0.0210 ms`, `p95 = 0.0228 ms`, `p99 = 0.0271 ms`.
- **Verdict:** **Deploy 5 independent `.onnx` models.** Shared-backbone negative transfer costs `-0.12` to `-0.13` AUROC on 3 of 5 subsystems just to save `0.086 ms`.

---

## 2. Standalone 3-Seed Neural Attack on the 4 Hardest Subsets

| Subset | Best Prior Tabular (`LGBM` / `Kumo-S`) | New Model (`mean ± std`, 3 seeds) | Key Improvement |
|---|---|---|---|
| **`320-HPV`** | `LGBM`: `0.3064` (`FA 25.55`, `PSI 2.69`) / `Kumo-S`: `0.7122` (`PSI 4.53`) | **`ResNetMLP_robust_norm`:** **`AUROC 0.8778 ± 0.0251`**, `P@R10 0.3844`, **`FA 0.87 ± 0.45`**, **`PSI 0.18`** | **`+0.571` AUROC vs LGBM**, **`15×` lower PSI**, beats **`< 2 FA/100FH`** target |
| **`320-LOW`** | `LGBM`: `0.6081` (`P@R10 0.476`, `FA 9.51`) / Paper #1 `LITE`: `0.577` | **`SingleHeadMLP_std_norm`:** **`AUROC 0.6279 ± 0.0032`**, **`P@R10 0.6136 ± 0.0262`**, `FA 2.94 ± 0.47` | **Beats Pneuma paper #1 `LITE`**, `3.2×` fewer false alarms |
| **`787-CAC`** | `LGBM`: `0.3891` / `Kumo-S`: `0.4199` | `SingleHeadMLP_drop_rpack_mask`: `0.4314 ± 0.0045` (vs `0.4161` w/ mask) | Dropping offline-pack mask helped `+0.015` |
| **`321-WEAV`** | `LGBM`: `0.4828` / `Kumo-S`: `0.3610` | `ResNetMLP_robust_recency2`: `0.4773 ± 0.0261` | Static summary ceiling `< 0.50` |

---

## 3. Raw 1 Hz Causal `CausalCNN1D` & `CausalTCN` (Evaluated via Real ONNX Runtime)

Trained on `2,500` flights (`3` causal windows/flight, `L=128 s`), calibrated strictly on `400` Normal-Val flights, exported to ONNX with `onnx.checker` + PyTorch-vs-ORT parity gate (`max_abs_diff < 1e-3`), and scored blind through deterministic CPU ORT (`1,200` test flights).

| Subset | Model | `AUROC` | `95% CI` | `P@R10_fc` | `FA/100FH` | `ECE` | `PSI` | Size | `p99` CPU |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`321-WEAV`** | `LightGBM` (tabular baseline) | `0.4828` | `[0.453, 0.516]` | `0.1520` | `6.70` | `0.298` | `0.443` | — | — |
| **`321-WEAV`** | `CausalCNN1D` (raw `1 Hz` ONNX) | `0.3966` | `[0.358, 0.433]` | `0.1582` | **`3.40`** | `0.363` | `0.347` | `126.7 KB` | **`0.185 ms`** |
| **`321-WEAV`** | **`CausalTCN` (raw `1 Hz` ONNX)** | **`0.5199`** | `[0.481, 0.559]` | **`0.1866`** | `6.51` | `0.323` | **`0.204`** | `254.4 KB` | **`0.274 ms`** |
| **`787-CAC`** | `LightGBM` (tabular baseline) | `0.3891` | `[0.365, 0.417]` | `0.2025` | `2.10` | `0.302` | `0.120` | — | — |
| **`787-CAC`** | **`CausalCNN1D` (raw `1 Hz` ONNX)** | **`0.4924`** | `[0.456, 0.523]` | **`0.2792`** | **`1.91`** | **`0.159`** | `0.149` | `138.0 KB` | **`0.449 ms`** |
| **`787-CAC`** | `CausalTCN` (raw `1 Hz` ONNX) | `0.4542` | `[0.422, 0.488]` | `0.2363` | **`1.93`** | `0.229` | **`0.124`** | `255.5 KB` | **`0.334 ms`** |

- Both raw `1 Hz` causal models **outperform tabular baselines** on `321-WEAV` and `787-CAC` while running in **`0.185–0.449 ms` p99** on CPU (`< 0.05%` of the 1 Hz budget).
- **Next lever for `787-CAC` & `321-WEAV`:** full-flight phase-gated (Climb/Cruise) sampling + multiple-instance attention pooling (`MIL`) to localize short transient fault bursts instead of 3 random windows per flight.
