# Pneuma Flight Sensor Anomaly Detection

Production-grade **core ML/DL anomaly detection & early-warning pipeline** built on the [Pneuma](https://arxiv.org/abs/2610.37563) commercial aviation benchmark (**KDD 2027 Datasets & Benchmarks Track**, **74,633 flights**, **987,871,816 rows**, CC BY 4.0).

> **Note:** Raw `.tsfile` binaries and converted Parquet shards live exclusively outside Git tracking via [`.gitignore`](.gitignore). Follow the setup below to reproduce the dataset locally.

## Objectives
1. **Metric-aligned modeling:** Beat published baselines on **flight-level `P@R10` (Precision @ ≥10% Recall)**, **AUROC**, and **VUS-PR** without future data leakage.
2. **Confounder-audited chronological backtesting:** Train on earlier flights, calibrate thresholds strictly on validation flights, and evaluate blind on the most recent held-out flights (plus contemporaneous-normal audits).
3. **Real-time onboard streaming deployment:** Export compact models to **ONNX** and serve low-latency **causal sliding-window inference** locally (RTX 3050 4 GB VRAM).

## Project Structure
```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (ruff + pytest)
├── docs/
│   └── STRATEGY_TASK_LOG.md        # Locked splitting & causal preprocessing strategy log
├── eda/
│   ├── run_eda_a320.py             # Reproducible Airbus A320 EDA (5 subsets)
│   ├── run_eda_a321.py             # Reproducible Airbus A321 EDA (2 subsets)
│   ├── run_eda_b777.py             # Reproducible Boeing B777 EDA (777-PRSOV)
│   ├── run_eda_b787.py             # Reproducible Boeing B787 EDA (787-CAC)
│   ├── a320/                       # EDA_REPORT_A320.md, eda_a320.json, 7 PNGs
│   ├── a321/                       # EDA_REPORT_A321.md, eda_a321.json, 6 PNGs
│   ├── b777/                       # EDA_REPORT_B777.md, eda_b777.json, 7 PNGs
│   ├── b787/                       # EDA_REPORT_B787.md, eda_b787.json, 6 PNGs
│   └── audit/                      # Cross-fleet EDA re-audit, dedup reports & split research
├── scripts/
│   └── colab_fast_parquet.py       # Zero-IPC TsFile -> Zstd Parquet converter (Linux/Colab)
├── src/
│   ├── consolidate_airbus.py       # A320/A321 flight-ID sorting & overlap audit
│   ├── consolidate_boeing.py       # B777/B787 flight-ID sorting & overlap audit
│   ├── dedup_airbus.py             # Strict Airbus deduplication (0 N∩F, 0 dupes)
│   ├── dedup_boeing.py             # Strict Boeing deduplication (0 N∩F, 0 dupes)
│   ├── splits.py                   # Leakage-free chronological & walk-forward splits
│   └── preprocess.py               # Causal 1 Hz sanitization & frozen Normal-Train scaler
├── tests/                          # Unit tests (metrics, splits, causal preprocessing)
├── environment.yml                 # Reproducible Conda spec (Python 3.12)
└── requirements.txt                # Pip dependencies (training, ONNX, API, dev)
```

## Dataset Setup (Zero Data in Git)
The upstream `tsfile==2.5.0` parser requires Linux (or WSL / Google Colab). Convert all 9 subsets (`74,633` flights, `987.9M` rows) into Zstd-compressed Parquet shards once using [`scripts/colab_fast_parquet.py`](scripts/colab_fast_parquet.py):

```bash
# On Google Colab / Linux (pass HF_TOKEN via environment variable if desired)
export HF_TOKEN=<your_hf_token>
python scripts/colab_fast_parquet.py \
  --subsets ALL \
  --samples-per-label 8 \
  --dl-workers 64 \
  --cleanup-raw
```

Place the resulting shards at `data/parquet/<subset>/{normal,fault_warning}_shard_XX.parquet`. All local EDA, training, and serving scripts read Parquet directly with zero `tsfile` dependency.

## Completed Exploratory Data Analysis
| Aircraft | Subsets | Flights | Rows | Report |
| :--- | :--- | ---: | ---: | :--- |
| **Airbus A320** | `DIFF`, `HPV`, `PRV`, `WEAV`, `LOW` | 38,948 | 392.3M | [EDA_REPORT_A320.md](eda/a320/EDA_REPORT_A320.md) |
| **Airbus A321** | `DIFF`, `WEAV` | 16,946 | 171.5M | [EDA_REPORT_A321.md](eda/a321/EDA_REPORT_A321.md) |
| **Boeing B777** | `PRSOV` | 6,400 | 183.2M | [EDA_REPORT_B777.md](eda/b777/EDA_REPORT_B777.md) |
| **Boeing B787** | `CAC` | 12,339 | 240.8M | [EDA_REPORT_B787.md](eda/b787/EDA_REPORT_B787.md) |
| **Cross-Fleet Audit** | All 9 subsets (N=1,800) | 74,633 | 987.9M | [EDA_AUDIT_REPORT.md](eda/audit/EDA_AUDIT_REPORT.md) |

## Local Environment & Tests
```bash
conda env create -f environment.yml
conda activate pneuma-ad
pytest -v
```
