# Antigravity Build Specification: Concrete Mixer Drum Optimizer

> **How to use this file:** Open your project folder in **Google Antigravity**, switch to **Autonomous Mode** (`Shift + Tab`), and either paste the `/teamwork` prompt below or instruct Antigravity directly:  
> `/teamwork Read PROMPT.md and build, verify, and run the entire project.`

---

## Prompt for Google Antigravity

```text
/teamwork Build a 2D Discrete Element Method (DEM) particle physics simulation of a concrete mixer drum in Python to find the optimal drum tilt angle, rotation speed (RPM), and internal blade configuration for fastest homogeneous mixing.

1. Physics Engine (mixer_sim.py):
   - Simulate 300+ discrete particles representing three distinct concrete components: coarse aggregate (gravel, larger radius/mass), fine sand (medium radius/mass), and wet cement/water paste (smaller radius, viscous cohesion).
   - Model a rotating circular drum cross-section of radius R with internal lifting blades attached to the inner wall.
   - Implement soft-sphere DEM contact mechanics: gravity (scaled by effective drum tilt angle), spring-dashpot normal repulsion, tangential Coulomb friction against drum walls and blades, centrifugal acceleration, and adjustable inter-particle paste cohesion/viscosity (representing concrete slump).
   - Ensure numerical stability with an appropriate fixed timestep (dt) and fast vectorized NumPy computations.

2. Mixing Metric & Parallel Optimizer (optimize_mixer.py):
   - Divide the active drum area into spatial grid sectors and compute a quantitative Homogeneity Index H(t) in [0, 1] at each timestep, measuring how closely every sector's local gravel/sand/paste ratio matches the global target mix ratio (penalizing size segregation and unmixed dead zones).
   - Track rotational mechanical energy / torque cost per batch.
   - Use Python multiprocessing to run a parallel parameter sweep across:
     * Drum rotation speed (RPM: e.g., 8 to 35 RPM)
     * Drum tilt angle (e.g., 15° to 45° from horizontal)
     * Number of internal lifting blades (2, 3, or 4 blades)
     * Blade pitch/mounting angle (e.g., 0° radial to 45° forward/backward tilt)
   - Log all simulation trials, final Homogeneity Index, time-to-90%-homogeneity, Froude number, flow regime classification (slumping, cascading, centrifuging), and energy score to `mixer_results.csv`.
   - Print a clear summary of the #1 optimal configuration.

3. Interactive Streamlit Dashboard (app.py):
   - Load `mixer_results.csv` and highlight the optimal winning parameters (best RPM, tilt angle, blade count, blade angle, and achieved Homogeneity Index).
   - Provide an interactive 2D simulation sandbox with sidebar sliders (RPM, drum tilt angle, blade count, blade angle, concrete slump/viscosity, and simulation duration) plus a "Run Simulation" button.
   - Display a smooth animated 2D visual playback (or frame scrubber) of the rotating drum, internal blades, and color-coded particles (gravel, sand, cement paste) alongside a live-updating Homogeneity Index vs. Time chart.
   - Include interactive Plotly heatmaps and scatter plots from `mixer_results.csv` comparing RPM vs. Homogeneity, Froude number regimes, and blade configurations.

4. Setup, Verification & Notification:
   - Generate a clean `requirements.txt` (`streamlit`, `numpy`, `scipy`, `pandas`, `plotly`).
   - Run automated verification tests to confirm `mixer_sim.py` conserves particle count without numerical explosion, `optimize_mixer.py` generates a valid `mixer_results.csv`, and `app.py` launches cleanly without syntax or runtime errors.
   - Execute the full optimization sweep so `mixer_results.csv` is pre-populated and ready to view.
   - Notify me as soon as all files are verified and the Streamlit app is ready to launch.
```

---

## Expected File Outputs

After Antigravity finishes running, your folder should contain:
* `mixer_sim.py` — Vectorized 2D DEM granular physics simulation engine
* `optimize_mixer.py` — Parallel parameter sweep and Homogeneity Index scorer
* `mixer_results.csv` — Dataset of all tested RPM, tilt, and blade combinations
* `app.py` — Interactive Streamlit dashboard with 2D visual playback and analytics
* `requirements.txt` — Python package dependencies

## Quick Launch Command

Once notified that the build is complete, start the app locally with:

```bash
streamlit run app.py
```
