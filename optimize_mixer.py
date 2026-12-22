"""Parallel parameter sweep optimizer for the 2D concrete mixer drum.

Sweeps drum rotation speed (RPM), drum tilt angle, internal lifting blade count,
and blade pitch angle using Python multiprocessing, scores each trial with the
multi-species Lacey Homogeneity Index, time-to-90%-homogeneity, and rotational
mechanical energy cost, and saves all results to ``mixer_results.csv``.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from mixer_sim import MixerConfig, run_simulation


CSV_COLUMNS = [
    "trial_id",
    "rpm",
    "tilt_deg",
    "n_blades",
    "blade_angle_deg",
    "slump_mm",
    "duration_s",
    "initial_homogeneity",
    "final_homogeneity",
    "max_homogeneity",
    "time_to_90_s",
    "froude_number",
    "flow_regime",
    "total_energy_j",
    "avg_torque_nm",
    "energy_score",
    "overall_score",
]


def run_single_trial(params: Dict[str, object]) -> Dict[str, object]:
    """Top-level picklable worker function to execute one DEM simulation trial."""
    cfg = MixerConfig(
        rpm=float(params["rpm"]),
        tilt_deg=float(params["tilt_deg"]),
        n_blades=int(params["n_blades"]),
        blade_angle_deg=float(params["blade_angle_deg"]),
        slump_mm=float(params["slump_mm"]),
        duration_s=float(params["duration_s"]),
        seed=int(params.get("seed", 42)),
    )
    res = run_simulation(cfg, record_frames=False)
    row = res.to_summary_dict()
    row["trial_id"] = int(params["trial_id"])
    return row


def build_parameter_grid(
    quick: bool = False,
    duration_s: float = 10.0,
    slump_mm: float = 100.0,
) -> List[Dict[str, object]]:
    """Construct the list of parameter dictionaries for the sweep."""
    if quick:
        rpms = [8.0, 20.0, 35.0]
        tilts = [15.0, 30.0, 45.0]
        blades = [2, 4]
        blade_angles = [0.0, 30.0]
        eff_duration = min(duration_s, 4.0)
    else:
        rpms = [8.0, 14.0, 20.0, 26.0, 32.0, 35.0]
        tilts = [15.0, 25.0, 35.0, 45.0]
        blades = [2, 3, 4]
        blade_angles = [-30.0, 0.0, 20.0, 45.0]
        eff_duration = duration_s

    trials: List[Dict[str, object]] = []
    for idx, (rpm, tilt, n_blades, b_angle) in enumerate(
        itertools.product(rpms, tilts, blades, blade_angles), start=1
    ):
        trials.append(
            {
                "trial_id": idx,
                "rpm": rpm,
                "tilt_deg": tilt,
                "n_blades": n_blades,
                "blade_angle_deg": b_angle,
                "slump_mm": slump_mm,
                "duration_s": eff_duration,
                "seed": 42,
            }
        )
    return trials


def score_results(df: pd.DataFrame) -> pd.DataFrame:
    """Compute energy_score and overall_score, then sort best-first."""
    out = df.copy()

    e_min = float(out["total_energy_j"].min())
    e_max = float(out["total_energy_j"].max())
    if e_max - e_min > 1e-9:
        out["energy_score"] = (e_max - out["total_energy_j"]) / (e_max - e_min)
    else:
        out["energy_score"] = 1.0

    # Reward reaching H >= 0.90 faster relative to total duration
    t90 = pd.to_numeric(out["time_to_90_s"], errors="coerce")
    dur = pd.to_numeric(out["duration_s"], errors="coerce").clip(lower=1e-6)
    speed_score = np.where(t90.notna(), np.clip(1.0 - (t90 / dur), 0.0, 1.0), 0.0)

    out["overall_score"] = (
        0.55 * out["final_homogeneity"]
        + 0.30 * speed_score
        + 0.15 * out["energy_score"]
    )

    out = out.sort_values(
        by=["overall_score", "final_homogeneity", "energy_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return out[CSV_COLUMNS]


def run_sweep(
    output_path: Path,
    quick: bool = False,
    workers: int | None = None,
    duration_s: float = 10.0,
    slump_mm: float = 100.0,
) -> Tuple[pd.DataFrame, float]:
    """Execute the full parallel parameter sweep and write results to CSV."""
    trials = build_parameter_grid(quick=quick, duration_s=duration_s, slump_mm=slump_mm)
    n_workers = workers if workers and workers > 0 else max(1, min(os.cpu_count() or 4, len(trials)))

    print(
        f"Launching {'quick' if quick else 'full'} sweep: {len(trials)} trials "
        f"| duration={trials[0]['duration_s']:.1f}s | slump={slump_mm:.0f}mm "
        f"| workers={n_workers}"
    )

    t0 = time.perf_counter()
    rows: List[Dict[str, object]] = []
    done = 0
    step_report = max(1, len(trials) // 10)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(run_single_trial, p) for p in trials]
        for fut in as_completed(futures):
            rows.append(fut.result())
            done += 1
            if done % step_report == 0 or done == len(trials):
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(trials) - done) / max(rate, 1e-6)
                print(f"  Progress: {done:3d}/{len(trials)} ({100.0 * done / len(trials):5.1f}%) | {elapsed:5.1f}s elapsed | ETA {eta:4.1f}s", flush=True)

    elapsed_total = time.perf_counter() - t0
    df = score_results(pd.DataFrame(rows))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.5f")
    return df, elapsed_total


def verify_top_candidates(
    df: pd.DataFrame,
    top_k: int = 5,
    n_seeds: int = 3,
    workers: int | None = None,
) -> pd.DataFrame:
    """Re-evaluate the top-k sweep candidates across multiple distinct random seeds.

    Reuses the seed=42 row already present in ``df`` and runs the remaining
    ``(n_seeds - 1) * top_k`` trials in parallel. Per-seed ``energy_score`` is
    normalized using the full sweep's ``total_energy_j`` min/max bounds so the
    resulting ``overall_score`` is directly comparable to the sweep ranking.
    """
    if df.empty or top_k <= 0 or n_seeds <= 0:
        return pd.DataFrame()

    seeds = [42 + 1000 * i for i in range(n_seeds)]
    top_df = df.head(min(top_k, len(df))).reset_index(drop=True)

    e_min = float(df["total_energy_j"].min())
    e_max = float(df["total_energy_j"].max())

    def _compute_score(row: Dict[str, object]) -> float:
        e_val = float(row["total_energy_j"])
        if e_max - e_min > 1e-9:
            e_score = float(np.clip((e_max - e_val) / (e_max - e_min), 0.0, 1.0))
        else:
            e_score = 1.0
        t90_val = row.get("time_to_90_s", np.nan)
        dur_val = max(float(row["duration_s"]), 1e-6)
        if t90_val is not None and pd.notna(t90_val):
            s_score = float(np.clip(1.0 - (float(t90_val) / dur_val), 0.0, 1.0))
        else:
            s_score = 0.0
        return float(0.55 * float(row["final_homogeneity"]) + 0.30 * s_score + 0.15 * e_score)

    # Collect existing seed=42 results and queue remaining seed trials
    per_cand_rows: Dict[int, List[Dict[str, object]]] = {}
    jobs: List[Dict[str, object]] = []
    for rank_idx, cand in top_df.iterrows():
        tid = int(cand["trial_id"])
        per_cand_rows[tid] = [cand.to_dict()]
        for s in seeds[1:]:
            jobs.append(
                {
                    "trial_id": tid,
                    "rpm": float(cand["rpm"]),
                    "tilt_deg": float(cand["tilt_deg"]),
                    "n_blades": int(cand["n_blades"]),
                    "blade_angle_deg": float(cand["blade_angle_deg"]),
                    "slump_mm": float(cand["slump_mm"]),
                    "duration_s": float(cand["duration_s"]),
                    "seed": int(s),
                }
            )

    if jobs:
        n_workers = workers if workers and workers > 0 else max(1, min(os.cpu_count() or 4, len(jobs)))
        print(f"Verifying Top {len(top_df)} candidates across {n_seeds} seeds ({len(jobs)} extra runs, workers={n_workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(run_single_trial, job) for job in jobs]
            for fut in as_completed(futures):
                res_row = fut.result()
                per_cand_rows[int(res_row["trial_id"])].append(res_row)

    summary_rows: List[Dict[str, object]] = []
    for rank_idx, cand in top_df.iterrows():
        tid = int(cand["trial_id"])
        c_rows = per_cand_rows[tid]
        h_vals = np.array([float(r["final_homogeneity"]) for r in c_rows], dtype=np.float64)
        score_vals = np.array([_compute_score(r) for r in c_rows], dtype=np.float64)
        t90_vals = [float(r["time_to_90_s"]) for r in c_rows if r.get("time_to_90_s") is not None and pd.notna(r["time_to_90_s"])]

        summary_rows.append(
            {
                "rank": int(rank_idx + 1),
                "trial_id": tid,
                "rpm": float(cand["rpm"]),
                "tilt_deg": float(cand["tilt_deg"]),
                "n_blades": int(cand["n_blades"]),
                "blade_angle_deg": float(cand["blade_angle_deg"]),
                "flow_regime": str(cand["flow_regime"]),
                "h_mean": float(np.mean(h_vals)),
                "h_std": float(np.std(h_vals, ddof=0)),
                "score_mean": float(np.mean(score_vals)),
                "score_std": float(np.std(score_vals, ddof=0)),
                "t90_mean": float(np.mean(t90_vals)) if t90_vals else np.nan,
                "seeds_reaching_90": f"{len(t90_vals)}/{len(c_rows)}",
            }
        )

    return pd.DataFrame(summary_rows)


def print_summary(
    df: pd.DataFrame,
    output_path: Path,
    elapsed_s: float,
    verification_df: pd.DataFrame | None = None,
) -> None:
    """Print the #1 optimal configuration, Top 5 table, multi-seed check, and regime breakdown."""
    best = df.iloc[0]
    t90_str = f"{best['time_to_90_s']:.2f} s" if pd.notna(best["time_to_90_s"]) else "Not reached"

    print("\n" + "=" * 72)
    print("  #1 OPTIMAL CONCRETE MIXER CONFIGURATION")
    print("=" * 72)
    print(f"  Trial ID             : {int(best['trial_id'])}")
    print(f"  Drum Rotation Speed  : {best['rpm']:.1f} RPM")
    print(f"  Drum Tilt Angle      : {best['tilt_deg']:.1f} deg")
    print(f"  Lifting Blades       : {int(best['n_blades'])} blades")
    print(f"  Blade Pitch Angle    : {best['blade_angle_deg']:+.1f} deg")
    print(f"  Froude Number / Flow : {best['froude_number']:.3f} ({best['flow_regime']})")
    print(f"  Final Homogeneity H  : {best['final_homogeneity']:.4f} (max {best['max_homogeneity']:.4f})")
    print(f"  Time to 90% H        : {t90_str}")
    print(f"  Energy / Avg Torque  : {best['total_energy_j']:.1f} J / {best['avg_torque_nm']:.2f} N*m")
    print(f"  Energy Score         : {best['energy_score']:.4f}")
    print(f"  Overall Score        : {best['overall_score']:.4f}")
    print("-" * 72)
    print("  TOP 5 CONFIGURATIONS:")
    cols = ["rpm", "tilt_deg", "n_blades", "blade_angle_deg", "final_homogeneity", "time_to_90_s", "flow_regime", "energy_score", "overall_score"]
    print(df[cols].head(5).to_string(index=False))
    if verification_df is not None and not verification_df.empty:
        print("-" * 72)
        print("  TOP-K MULTI-SEED VERIFICATION (mean +/- std):")
        disp_rows = []
        for _, vr in verification_df.iterrows():
            t90_disp = f"{vr['t90_mean']:.2f}s" if pd.notna(vr["t90_mean"]) else "—"
            disp_rows.append(
                {
                    "rank": int(vr["rank"]),
                    "rpm": vr["rpm"],
                    "tilt": vr["tilt_deg"],
                    "blades": int(vr["n_blades"]),
                    "pitch": vr["blade_angle_deg"],
                    "H (mean±std)": f"{vr['h_mean']:.4f} ± {vr['h_std']:.4f}",
                    "score (mean±std)": f"{vr['score_mean']:.4f} ± {vr['score_std']:.4f}",
                    "t90_avg": t90_disp,
                    "reached_90": vr["seeds_reaching_90"],
                }
            )
        print(pd.DataFrame(disp_rows).to_string(index=False))
    print("-" * 72)
    print("  FLOW REGIME BREAKDOWN:")
    regime_stats = df.groupby("flow_regime", as_index=False).agg(
        trials=("trial_id", "count"),
        mean_H=("final_homogeneity", "mean"),
        max_H=("final_homogeneity", "max"),
        mean_energy_j=("total_energy_j", "mean"),
    )
    print(regime_stats.to_string(index=False))
    print("-" * 72)
    print(f"  Saved {len(df)} trials to {output_path} in {elapsed_s:.1f}s")
    print("=" * 72 + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel 2D DEM concrete mixer optimizer.")
    parser.add_argument("--quick", action="store_true", help="Run a small fast smoke-test sweep.")
    parser.add_argument("--workers", type=int, default=0, help="Number of worker processes (0 = auto).")
    parser.add_argument("--duration", type=float, default=8.0, help="Simulation duration per trial [s].")
    parser.add_argument("--slump", type=float, default=100.0, help="Concrete slump [mm].")
    parser.add_argument(
        "--verify-seeds",
        type=int,
        default=3,
        help="Number of distinct random seeds to verify top-k candidates (0 to disable).",
    )
    parser.add_argument(
        "--verify-top-k",
        type=int,
        default=5,
        help="Number of top candidates to validate across multiple seeds.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "mixer_results.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results_df, total_s = run_sweep(
        output_path=args.output,
        quick=args.quick,
        workers=args.workers or None,
        duration_s=args.duration,
        slump_mm=args.slump,
    )
    verif_df = None
    if args.verify_seeds > 0 and args.verify_top_k > 0:
        verif_df = verify_top_candidates(
            results_df,
            top_k=args.verify_top_k,
            n_seeds=args.verify_seeds,
            workers=args.workers or None,
        )
    print_summary(results_df, args.output, total_s, verification_df=verif_df)
