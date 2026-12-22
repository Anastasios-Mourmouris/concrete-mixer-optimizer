"""Automated verification test suite for the Concrete Mixer Drum Optimizer.

Run directly with:
    python test_mixer.py
"""

from __future__ import annotations

import py_compile
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from mixer_sim import (
    ConcreteMixerSim,
    MixerConfig,
    classify_regime,
    compute_homogeneity_index,
    run_simulation,
)
from optimize_mixer import CSV_COLUMNS, run_sweep, verify_top_candidates

ROOT = Path(__file__).resolve().parent


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def test_physics_conservation_and_stability() -> None:
    cfg = MixerConfig(rpm=20.0, tilt_deg=25.0, n_blades=3, blade_angle_deg=20.0, duration_s=8.0)
    res = run_simulation(cfg, record_frames=True)

    _assert(res.particle_count_start >= 300, f"Expected >= 300 particles, got {res.particle_count_start}")
    _assert(
        res.particle_count_start == res.particle_count_end,
        f"Particle count not conserved: {res.particle_count_start} vs {res.particle_count_end}",
    )
    _assert(np.all(np.isfinite(res.homogeneity)), "NaN/Inf in homogeneity time series")
    _assert(np.all(np.isfinite(res.cumulative_energy_j)), "NaN/Inf in energy time series")
    _assert(np.all(np.isfinite(res.power_w)), "NaN/Inf in power time series")
    _assert(res.frames is not None, "Expected frames when record_frames=True")
    _assert(np.all(np.isfinite(res.frames["positions"])), "NaN/Inf in frame positions")
    _assert(res.max_speed < 12.0, f"Particle speed exploded: max_speed={res.max_speed:.2f} m/s")
    _assert(
        res.max_radius_ratio < 1.08,
        f"Particle escaped drum wall: max_radius_ratio={res.max_radius_ratio:.4f}",
    )
    _assert(0.0 <= res.initial_homogeneity <= 1.0, f"H(0) out of bounds: {res.initial_homogeneity}")
    _assert(0.0 <= res.final_homogeneity <= 1.0, f"H_final out of bounds: {res.final_homogeneity}")
    _assert(res.total_energy_j > 0.0, f"Expected positive energy, got {res.total_energy_j}")
    _assert(res.avg_torque_nm > 0.0, f"Expected positive avg torque, got {res.avg_torque_nm}")
    _assert(
        res.final_homogeneity > res.initial_homogeneity + 0.25,
        f"Insufficient mixing improvement: H(0)={res.initial_homogeneity:.3f} -> Hf={res.final_homogeneity:.3f}",
    )


def test_determinism() -> None:
    cfg = MixerConfig(rpm=20.0, tilt_deg=25.0, n_blades=3, blade_angle_deg=20.0, duration_s=2.0, seed=123)
    r1 = run_simulation(cfg)
    r2 = run_simulation(cfg)
    _assert(
        np.isclose(r1.final_homogeneity, r2.final_homogeneity, atol=1e-12),
        f"Non-deterministic homogeneity: {r1.final_homogeneity} vs {r2.final_homogeneity}",
    )
    _assert(
        np.isclose(r1.total_energy_j, r2.total_energy_j, atol=1e-12),
        f"Non-deterministic energy: {r1.total_energy_j} vs {r2.total_energy_j}",
    )


def test_flow_regimes_and_slump_sensitivity() -> None:
    r_slump = run_simulation(MixerConfig(rpm=8.0, tilt_deg=15.0, duration_s=2.0))
    r_casc = run_simulation(MixerConfig(rpm=20.0, tilt_deg=25.0, duration_s=2.0))
    r_cent = run_simulation(MixerConfig(rpm=35.0, tilt_deg=45.0, duration_s=2.0))

    _assert(r_slump.flow_regime == "slumping", f"Expected slumping at 8 RPM/15°, got {r_slump.flow_regime} (Fr={r_slump.froude_number:.3f})")
    _assert(r_casc.flow_regime == "cascading", f"Expected cascading at 20 RPM/25°, got {r_casc.flow_regime} (Fr={r_casc.froude_number:.3f})")
    _assert(r_cent.flow_regime == "centrifuging", f"Expected centrifuging at 35 RPM/45°, got {r_cent.flow_regime} (Fr={r_cent.froude_number:.3f})")
    _assert(classify_regime(0.05) == "slumping", "classify_regime failed for 0.05")
    _assert(classify_regime(0.30) == "cascading", "classify_regime failed for 0.30")
    _assert(classify_regime(0.95) == "centrifuging", "classify_regime failed for 0.95")

    r_stiff = run_simulation(MixerConfig(rpm=20.0, tilt_deg=25.0, slump_mm=25.0, duration_s=4.0))
    r_wet = run_simulation(MixerConfig(rpm=20.0, tilt_deg=25.0, slump_mm=225.0, duration_s=4.0))
    _assert(
        not np.isclose(r_stiff.final_homogeneity, r_wet.final_homogeneity, atol=1e-4)
        or not np.isclose(r_stiff.total_energy_j, r_wet.total_energy_j, atol=1e-2),
        "Slump setting had no measurable effect on physics output",
    )


def test_homogeneity_metric_bounds() -> None:
    # Perfectly separated left/right halves should have much lower H than random mix
    rng = np.random.default_rng(7)
    n = 300
    species = np.array([0] * 60 + [1] * 105 + [2] * 135)

    # Segregated
    pos_seg = np.zeros((n, 2))
    pos_seg[species == 0] = rng.uniform([-0.45, -0.35], [-0.20, 0.25], size=(60, 2))
    pos_seg[species == 1] = rng.uniform([-0.10, -0.35], [0.10, 0.25], size=(105, 2))
    pos_seg[species == 2] = rng.uniform([0.20, -0.35], [0.45, 0.25], size=(135, 2))
    h_seg = compute_homogeneity_index(pos_seg, species, drum_radius=0.60, grid_n=6)

    # Randomly mixed
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n)
    rad = 0.50 * np.sqrt(rng.uniform(0.0, 1.0, size=n))
    pos_mix = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    h_mix = compute_homogeneity_index(pos_mix, species, drum_radius=0.60, grid_n=6)

    _assert(h_seg < 0.30, f"Segregated H too high: {h_seg:.3f}")
    _assert(h_mix > 0.75, f"Random mix H too low: {h_mix:.3f}")
    _assert(h_mix > h_seg + 0.5, f"Expected H_mix >> H_seg, got {h_mix:.3f} vs {h_seg:.3f}")


def test_stability_diagnostics_and_high_rpm() -> None:
    sim = ConcreteMixerSim(MixerConfig(rpm=42.0, tilt_deg=45.0, n_blades=4, blade_angle_deg=20.0, duration_s=4.0))
    diag = sim.stability_diagnostics()
    _assert(diag["is_stable"] is True, f"Expected stable timestep diagnostics, got {diag}")
    _assert(
        float(diag["steps_per_collision_min"]) >= 20.0,
        f"Expected >= 20 steps/collision, got {diag['steps_per_collision_min']:.2f}",
    )

    res = sim.run(record_frames=False)
    _assert(res.particle_count_start == res.particle_count_end, "Particle count changed at high RPM")
    _assert(np.all(np.isfinite(res.homogeneity)), "NaN/Inf in high-RPM homogeneity")
    _assert(np.all(np.isfinite(res.cumulative_energy_j)), "NaN/Inf in high-RPM energy")
    _assert(res.max_speed < 10.0, f"High-RPM max speed too large: {res.max_speed:.2f} m/s")
    _assert(
        res.max_radius_ratio < 1.05,
        f"High-RPM containment exceeded 1.05: max_radius_ratio={res.max_radius_ratio:.4f}",
    )


def test_optimizer_quick_and_csv() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "quick.csv"
        df_q, _ = run_sweep(output_path=out, quick=True, workers=4, duration_s=2.0)
        _assert(out.exists(), "Quick sweep did not create CSV")
        _assert(list(df_q.columns) == CSV_COLUMNS, f"Unexpected quick CSV columns: {list(df_q.columns)}")
        _assert(len(df_q) == 36, f"Expected 36 quick trials, got {len(df_q)}")

        v_df = verify_top_candidates(df_q, top_k=2, n_seeds=2, workers=2)
        for col in ("h_mean", "h_std", "score_mean", "score_std"):
            _assert(col in v_df.columns, f"Missing multi-seed column '{col}'")
            _assert(np.all(np.isfinite(v_df[col])), f"Non-finite values in multi-seed column '{col}'")
        _assert(len(v_df) == 2, f"Expected 2 verified candidates, got {len(v_df)}")

    full_csv = ROOT / "mixer_results.csv"
    _assert(full_csv.exists(), f"Missing full optimization CSV: {full_csv}")
    df = pd.read_csv(full_csv)
    _assert(list(df.columns) == CSV_COLUMNS, f"Unexpected mixer_results.csv columns: {list(df.columns)}")
    _assert(len(df) >= 100, f"Expected >= 100 trials in mixer_results.csv, got {len(df)}")

    required_non_null = [c for c in CSV_COLUMNS if c != "time_to_90_s"]
    _assert(not df[required_non_null].isna().any().any(), "Unexpected NaNs in core columns of mixer_results.csv")
    _assert((df["final_homogeneity"] >= 0.0).all() and (df["final_homogeneity"] <= 1.0).all(), "final_homogeneity out of [0,1]")
    _assert((df["energy_score"] >= 0.0).all() and (df["energy_score"] <= 1.0).all(), "energy_score out of [0,1]")
    regimes = set(df["flow_regime"].unique())
    _assert(
        {"slumping", "cascading", "centrifuging"}.issubset(regimes),
        f"Expected all 3 flow regimes in CSV, got {regimes}",
    )
    _assert(
        df["overall_score"].iloc[0] >= df["overall_score"].iloc[-1],
        "mixer_results.csv is not sorted descending by overall_score",
    )


def test_app_syntax_and_figure_builders() -> None:
    app_path = ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    py_compile.compile(str(ROOT / "mixer_sim.py"), doraise=True)
    py_compile.compile(str(ROOT / "optimize_mixer.py"), doraise=True)

    # Check unified Streamlit dark theme config
    theme_cfg = ROOT / ".streamlit" / "config.toml"
    _assert(theme_cfg.exists(), f"Missing theme config: {theme_cfg}")
    theme_text = theme_cfg.read_text(encoding="utf-8")
    _assert('base = "dark"' in theme_text, "Expected base = \"dark\" in .streamlit/config.toml")

    import app as dashboard_app

    df = pd.read_csv(ROOT / "mixer_results.csv")
    figs = dashboard_app.build_analytics_figures(df, df.iloc[0])
    for key in ("heatmap_rpm_tilt", "heatmap_blades", "scatter_rpm", "froude_regimes"):
        _assert(key in figs and len(figs[key].data) > 0, f"Analytics figure '{key}' is empty")

    res = run_simulation(MixerConfig(rpm=20.0, tilt_deg=25.0, duration_s=2.0, record_fps=6.0), record_frames=True)
    anim = dashboard_app.build_drum_animation_figure(res)
    _assert(len(anim.frames) > 2, f"Expected animation frames, got {len(anim.frames)}")
    _assert(anim.layout.template.layout.paper_bgcolor is not None, "Expected dark template on drum animation")
    _assert(anim.layout.title.yref == "container", f"Expected container-anchored title, got {anim.layout.title.yref}")
    _assert(
        (anim.layout.margin.t or 0) >= 80,
        f"Expected top margin >= 80 to prevent title/legend overlap, got {anim.layout.margin.t}",
    )

    h_fig = dashboard_app.build_homogeneity_figure(res)
    e_fig = dashboard_app.build_energy_figure(res)
    _assert(len(h_fig.data) > 0 and len(e_fig.data) > 0, "Empty sandbox metric figures")

    cmp_fig = dashboard_app.build_regime_comparison_figure(
        {
            "Slumping": run_simulation(MixerConfig(rpm=8.0, tilt_deg=15.0, duration_s=1.0)),
            "Cascading": res,
            "Centrifuging": run_simulation(MixerConfig(rpm=38.0, tilt_deg=40.0, duration_s=1.0)),
        }
    )
    _assert(len(cmp_fig.data) == 3, f"Expected 3 regime overlay traces, got {len(cmp_fig.data)}")


def main() -> int:
    tests = [
        ("homogeneity_metric_bounds", test_homogeneity_metric_bounds),
        ("physics_conservation_and_stability", test_physics_conservation_and_stability),
        ("stability_diagnostics_and_high_rpm", test_stability_diagnostics_and_high_rpm),
        ("determinism", test_determinism),
        ("flow_regimes_and_slump_sensitivity", test_flow_regimes_and_slump_sensitivity),
        ("optimizer_quick_and_csv", test_optimizer_quick_and_csv),
        ("app_syntax_and_figure_builders", test_app_syntax_and_figure_builders),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()
    print(f"\nTest summary: {passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
