# Concrete Mixer Drum Optimizer

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://concrete-mixer-optimizer-dmfsgytweoo6kqpwxmbfpu.streamlit.app/)

**Live Demo:** [concrete-mixer-optimizer-dmfsgytweoo6kqpwxmbfpu.streamlit.app](https://concrete-mixer-optimizer-dmfsgytweoo6kqpwxmbfpu.streamlit.app/)

A vectorized 2D Discrete Element Method (DEM) particle physics simulation and parallel parameter optimizer for finding the drum rotation speed, tilt angle, lifting blade count, and blade pitch angle that achieve the fastest, most homogeneous concrete mix.

## Physics Model (`mixer_sim.py`)

The simulation models **320 polydisperse discrete particles** across three distinct concrete constituents inside a rotating circular drum cross-section (`R = 0.60 m`) with rotating internal lifting blades:

| Species | Count | Mean Radius | Density | Rheology |
| --- | --- | --- | --- | --- |
| Coarse Aggregate (Gravel) | 64 | `28.5 mm` | `2650 kg/m³` | Dry Coulomb friction |
| Fine Aggregate (Sand) | 112 | `18.0 mm` | `2600 kg/m³` | Dry Coulomb friction |
| Cement / Water Paste | 144 | `12.6 mm` | `2100 kg/m³` | Slump-dependent liquid-bridge cohesion & viscosity |

Key mechanics:
- **Soft-sphere DEM contact forces**: spring-dashpot normal repulsion (`K_N_PP = 4.0×10⁴ N/m`, `K_N_WALL = K_N_BLADE = 6.5×10⁴ N/m`, restitution `e = 0.25`) and regularized tangential Coulomb friction with particle rotational degrees of freedom.
- **Drum tilt coupling**: in-plane effective gravity `g_eff = g cos(tilt)` and rear-bulkhead axial drag scaled by `g sin(tilt)`.
- **Flow regime classification**: Froude number `Fr = ω²R / g_eff` classifies `slumping` (`Fr < 0.10`), `cascading` (`0.10 ≤ Fr < 0.75`), and `centrifuging` (`Fr ≥ 0.75`).
- **Numerical stability**: fixed symplectic Euler timestep `dt = 0.0004 s` providing **> 26 timesteps per collision** even for the lightest cement paste particles (`ConcreteMixerSim.stability_diagnostics()`), keeping particles strictly contained (`r/R < 1.05`) across high-RPM regimes up to 45 RPM.
- **Mechanical energy & torque accounting**: tracks shaft motor driving torque (`r × F_on_p`), instantaneous power, and cumulative batch energy.

## Homogeneity Metric & Optimization (`optimize_mixer.py`)

Mixing quality is quantified on a `6 × 6` spatial grid using the **multi-species Lacey Homogeneity Index** `H(t) ∈ [0, 1]`, which compares particle-weighted local species variance against completely segregated (`S₀²`) and finite-sample random-mix (`S_R²`) variance, penalizing both size segregation and unmixed dead zones.

`optimize_mixer.py` runs a parallel `ProcessPoolExecutor` sweep across **288 configurations**:
- **RPM**: `[8, 14, 20, 26, 32, 35]`
- **Tilt angle**: `[15°, 25°, 35°, 45°]`
- **Blade count**: `[2, 3, 4]`
- **Blade pitch angle**: `[-30°, 0°, +20°, +45°]`

Each trial is ranked by a composite score:
- `0.55 × final_homogeneity`
- `0.30 × speed_score` (rewarding faster time to `H = 0.90`)
- `0.15 × energy_score` (inverted min-max normalized batch energy)

After the sweep, the **Top 5 candidates** are automatically re-verified across **3 distinct random seeds** (`--verify-seeds 3 --verify-top-k 5`), reporting `mean ± std` for both `final_homogeneity` and `overall_score`.

## Current Verified #1 Optimal Configuration

From the 288-trial sweep (`dt = 0.0004 s`, `duration = 8.0 s`, `slump = 100 mm`):
- **Drum Rotation Speed**: `26.0 RPM` (`Fr = 0.500`, `cascading`)
- **Drum Tilt Angle**: `25.0°`
- **Internal Lifting Blades**: `2 blades` at `-30.0°` pitch
- **Single-seed (`seed = 42`)**: `H = 0.9849` (max `0.9988`), `t₉₀ = 2.80 s`, `E = 30.9 kJ`, `overall_score = 0.7975`
- **3-seed verification (`42, 1042, 2042`)**: `H = 0.9771 ± 0.0055`, `overall_score = 0.7820 ± 0.0190`, `t₉₀ avg = 3.13 s` (`3/3` reached `H = 0.90`)

## Interactive Dashboard (`app.py`)

Configured with a unified dark engineering theme (`.streamlit/config.toml`) and matching `plotly_dark` charts:
1. **2D Simulation Sandbox**: interactive sliders & presets, animated 2D drum cross-section with Play/Pause and time scrubber, `H(t)` curve with 90% target marker, and dual-axis energy/power chart.
2. **Side-by-Side Regime Comparison**: visually compare `Slumping` (8 RPM / 15°), `Cascading (Optimal)`, and `Centrifuging` (38 RPM / 40°) animations and overlaid `H(t)` curves simultaneously.
3. **Optimization Sweep Analytics**: interactive heatmaps (RPM × Tilt, Blade Count × Pitch), RPM vs. Homogeneity scatter by flow regime, Froude number regime plot, filters, sortable table, and CSV export.

## Installation & Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the automated test suite:
```bash
python test_mixer.py
```

Run the full parallel optimization sweep (with 3-seed Top-5 verification):
```bash
python optimize_mixer.py --duration 8.0 --verify-seeds 3 --verify-top-k 5
```

Quick smoke-test sweep:
```bash
python optimize_mixer.py --quick
```

Launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```

## Project Layout

- `mixer_sim.py` — Vectorized 2D soft-sphere DEM physics engine and stability diagnostics
- `optimize_mixer.py` — Multiprocessing parameter sweep and multi-seed Top-K verifier
- `mixer_results.csv` — Pre-populated 288-trial optimization dataset sorted by `overall_score`
- `app.py` — Unified dark-theme Streamlit dashboard with sandbox, regime comparison, and analytics
- `.streamlit/config.toml` — Streamlit dark theme configuration
- `test_mixer.py` — Automated verification suite (physics, stability, optimizer, UI layout & theme)
- `requirements.txt` — Python package dependencies
