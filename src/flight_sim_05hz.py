"""Airbus / Boeing-ready paced 0.5 Hz real-time flight telemetry simulator.

Streams REAL held-out chronological Test flights through our hardened FastAPI +
ONNX Runtime `/score_window` API (`src.serve`), applying:
  - Frozen Normal-Train `PhaseRobustScaler` (strictly causal)
  - Locked Normal-Val `P95` threshold + `AlarmStateMachine` (hysteresis + dwell)
  - Paced 0.5 Hz flight-time cadence (1 window every 2.0 s of flight time; configurable
    wall-clock pacing via `--pace-s` so reviewers can watch each tick live)
  - End-of-flight engineering summary (alarm decision, first-alarm time, peak score,
    dwell ticks, `p50/p95/p99` serving latency vs `2,000 ms` 0.5 Hz budget, and JSON log)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from src.features import get_subset_config
from src.preprocess import PhaseRobustScaler, sanitize_flight_causal
from src.serve import create_app


def _select_demo_flights(subset: str, n_normal: int = 1, n_fault: int = 1) -> pd.DataFrame:
    cfg = get_subset_config(subset)
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    man = pd.read_parquet(str(cfg["manifest_path"]))
    man = man.loc[man["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    valid_ids = set(man["flight_id"].astype(str))
    te = splits[(splits["split"] == "test") & (splits["flight_id"].astype(str).isin(valid_ids))].copy()
    te = te.merge(man[["flight_id", "dedup_rg_idx"]], on="flight_id", how="inner").sort_values("flight_ordinal")
    normals = te[te["label"] == 0].tail(n_normal)
    faults = te[te["label"] == 1].tail(n_fault)
    return pd.concat([normals, faults], ignore_index=True)


def run_simulation(
    subset: str,
    manifest_path: Path,
    pace_s: float = 0.25,
    flight_dt_s: float = 2.0,
    max_ticks_per_flight: int = 24,
    dwell_ticks: int = 2,
    n_normal: int = 1,
    n_fault: int = 1,
) -> dict[str, object]:
    cfg = get_subset_config(subset)
    feat_cols: list[str] = list(cfg["feature_cols"])  # type: ignore[arg-type]
    splits = pd.read_parquet(Path("data/splits") / f"{subset}_splits.parquet")
    man = pd.read_parquet(str(cfg["manifest_path"]))
    man = man.loc[man["subset"] == subset, ["flight_id", "dedup_rg_idx"]]
    pf = pq.ParquetFile(str(cfg["parquet_path"]))

    # Fit causal scaler strictly on Normal-Train sample (never Test!)
    tr_norm = (
        splits[(splits["split"] == "train") & (splits["label"] == 0)]
        .merge(man[["flight_id", "dedup_rg_idx"]], on="flight_id", how="inner")
        .sort_values("flight_ordinal")
    )
    fit_ids = tr_norm.iloc[np.linspace(0, len(tr_norm) - 1, min(200, len(tr_norm)), dtype=int)]
    scaler = PhaseRobustScaler(feat_cols)
    fit_frames = []
    for row in fit_ids.itertuples(index=False):
        raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        fit_frames.append(clean[feat_cols + ["flight_phase"]])
    scaler.fit(pd.concat(fit_frames, ignore_index=True))

    app = create_app(
        manifest_path=manifest_path,
        allow_threshold_override=False,
        dwell_ticks=dwell_ticks,
        cooldown_ticks=1,
    )
    client = TestClient(app)
    ready = client.get("/readyz")
    assert ready.status_code == 200, f"/readyz failed: {ready.text}"
    meta = ready.json()
    seq_len = int(meta["seq_len"])
    tau = float(meta["threshold"])
    budget_ms = flight_dt_s * 1000.0  # 0.5 Hz -> 2,000 ms budget

    demo_flights = _select_demo_flights(subset, n_normal=n_normal, n_fault=n_fault)
    print(
        f"\n========================================================================\n"
        f"PNEUMA 0.5 Hz LIVE FLIGHT TELEMETRY SIMULATION  |  {subset}\n"
        f"Model SHA-256 : {str(meta['model_sha256'])[:12]}...  (L={seq_len}, F={len(feat_cols)})\n"
        f"Threshold     : tau={tau:.6f} (locked Val-P95)  |  dwell={dwell_ticks} ticks\n"
        f"Cadence       : 0.5 Hz ({flight_dt_s:.1f}s flight-time/tick, {budget_ms:.0f} ms SLA budget)\n"
        f"Replay Pacing : {pace_s:.2f}s wall-clock/tick ({flight_dt_s / max(0.01, pace_s):.1f}x real-time)\n"
        f"========================================================================",
        flush=True,
    )

    flight_reports: list[dict[str, object]] = []
    for row in demo_flights.itertuples(index=False):
        fid = str(row.flight_id)
        true_label = "FAULT" if int(row.label) == 1 else "NORMAL"
        raw = pf.read_row_group(int(row.dedup_rg_idx)).to_pandas()
        clean = sanitize_flight_causal(raw, subset)
        sc = scaler.transform(clean[feat_cols + ["flight_phase"]])[feat_cols].to_numpy(dtype=np.float32)
        np.nan_to_num(sc, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(sc, -10.0, 10.0, out=sc)

        max_start = max(0, len(sc) - seq_len)
        starts = np.linspace(0, max_start, max_ticks_per_flight, dtype=int) if max_start > 0 else np.zeros(1, dtype=int)

        print(f"\n--- Flight {fid} | Ground Truth: {true_label} | Duration: {len(sc)} s ({len(sc)/60:.1f} min) ---", flush=True)
        print(f"{'Tick':>4} | {'Flight t':>8} | {'Score':>8} | {'Tau':>8} | {'State':>10} | {'Lat (ms)':>8} | {'Frozen':>6} | {'Clip%':>6}", flush=True)

        ticks: list[dict[str, object]] = []
        lats_ms: list[float] = []
        first_alarm_t: float | None = None
        alarm_ticks = 0
        raw_exceed_ticks = 0

        for idx, st in enumerate(starts):
            win = sc[st : st + seq_len]
            if len(win) < seq_len:
                pad = np.zeros((seq_len - len(win), len(feat_cols)), dtype=np.float32)
                win = np.vstack([pad, win])
            flight_t = float(st + seq_len)

            t0 = time.perf_counter()
            resp = client.post("/score_window", json={"flight_id": fid, "window": win.tolist()})
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200, f"/score_window error: {resp.text}"
            d = resp.json()
            lats_ms.append(e2e_ms)

            is_alarm = bool(d["is_anomaly"])
            raw_exc = bool(d["raw_exceeded"])
            if raw_exc:
                raw_exceed_ticks += 1
            if is_alarm:
                alarm_ticks += 1
                if first_alarm_t is None:
                    first_alarm_t = flight_t
            state_str = "ALERT!" if is_alarm else ("HOLD" if raw_exc else "OK")
            print(
                f"{idx + 1:4d} | {flight_t:7.0f}s | {d['score']:8.5f} | {d['threshold']:8.5f} | "
                f"{state_str:>10} | {e2e_ms:8.2f} | {len(d['frozen_channels']):6d} | {100.0*d['clipped_fraction']:5.2f}%",
                flush=True,
            )
            ticks.append(
                {
                    "tick": idx + 1,
                    "flight_t_s": flight_t,
                    "score": round(float(d["score"]), 6),
                    "raw_exceeded": raw_exc,
                    "is_anomaly": is_alarm,
                    "e2e_latency_ms": round(e2e_ms, 3),
                    "frozen_channels": d["frozen_channels"],
                    "clipped_fraction": round(float(d["clipped_fraction"]), 5),
                }
            )
            if pace_s > 0:
                time.sleep(pace_s)

        scores = np.array([t["score"] for t in ticks], dtype=np.float64)
        l_arr = np.array(lats_ms, dtype=np.float64)
        decision = "ALARM_RAISED" if alarm_ticks > 0 else "CLEARED_NORMAL"
        p99_ms = float(np.percentile(l_arr, 99))
        lead_time_min = round((float(len(sc)) - first_alarm_t) / 60.0, 2) if first_alarm_t is not None else None
        f_rep = {
            "flight_id": fid,
            "ground_truth": true_label,
            "duration_s": len(sc),
            "ticks_scored": len(ticks),
            "decision": decision,
            "correct": (decision == "ALARM_RAISED") == (true_label == "FAULT"),
            "first_alarm_t_s": first_alarm_t,
            "lead_time_before_end_min": lead_time_min,
            "raw_exceed_ticks": raw_exceed_ticks,
            "sustained_alarm_ticks": alarm_ticks,
            "peak_score": round(float(scores.max()), 6),
            "mean_score": round(float(scores.mean()), 6),
            "latency_p50_ms": round(float(np.percentile(l_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(l_arr, 95)), 2),
            "latency_p99_ms": round(p99_ms, 2),
            "budget_05hz_utilization_pct": round(100.0 * p99_ms / budget_ms, 3),
            "sla_05hz_pass": bool(p99_ms < budget_ms),
            "ticks": ticks,
        }
        flight_reports.append(f_rep)
        print(
            f"  [END-OF-FLIGHT SUMMARY] {fid} ({true_label}) -> {decision} "
            f"({'CORRECT' if f_rep['correct'] else 'MISS/FP'}) | "
            f"peak={f_rep['peak_score']:.5f} | alarm_ticks={alarm_ticks}/{len(ticks)} | "
            f"lead={lead_time_min} min | p50/p95/p99={f_rep['latency_p50_ms']}/{f_rep['latency_p95_ms']}/{f_rep['latency_p99_ms']} ms "
            f"({f_rep['budget_05hz_utilization_pct']}% of 2000 ms 0.5 Hz budget)",
            flush=True,
        )

    out = {
        "subset": subset,
        "manifest": str(manifest_path),
        "model_sha256": str(meta["model_sha256"])[:12],
        "cadence_hz": 1.0 / flight_dt_s,
        "pace_wall_s": pace_s,
        "dwell_ticks": dwell_ticks,
        "sla_budget_ms": budget_ms,
        "flights": flight_reports,
    }
    out_path = Path("results") / f"flight_sim_05hz_{subset.lower().replace('-', '_')}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[0.5 Hz SIM SAVED] {out_path}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Airbus/Boeing-ready 0.5 Hz live flight telemetry simulator")
    parser.add_argument("--subset", default="787-CAC")
    parser.add_argument("--manifest", default="artifacts/distill/manifests/manifest_787_cac.json")
    parser.add_argument("--pace-s", type=float, default=0.25, help="Wall-clock sleep per 0.5 Hz tick (0.25s = 8x real-time)")
    parser.add_argument("--max-ticks", type=int, default=20)
    parser.add_argument("--dwell-ticks", type=int, default=2)
    args = parser.parse_args()
    run_simulation(
        subset=args.subset,
        manifest_path=Path(args.manifest),
        pace_s=args.pace_s,
        max_ticks_per_flight=args.max_ticks,
        dwell_ticks=args.dwell_ticks,
    )


if __name__ == "__main__":
    main()
