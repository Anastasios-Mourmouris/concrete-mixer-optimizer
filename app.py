"""Interactive Streamlit dashboard for the Concrete Mixer Drum Optimizer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from mixer_sim import (
    MixerConfig,
    SPECIES_GRAVEL,
    SPECIES_PASTE,
    SPECIES_SAND,
    SimulationResult,
    compute_blade_segments,
    run_simulation,
)

RESULTS_CSV = Path(__file__).resolve().parent / "mixer_results.csv"

# Unified dark engineering palette matching .streamlit/config.toml
BG_COLOR = "#0f172a"
SURFACE_COLOR = "#1e293b"
BORDER_COLOR = "#334155"
TEXT_COLOR = "#f1f5f9"
MUTED_TEXT = "#cbd5e1"
GRID_COLOR = "rgba(148, 163, 184, 0.16)"

SPECIES_STYLE = {
    SPECIES_GRAVEL: {"name": "Gravel (Coarse)", "color": "#f59e0b", "size": 15, "line": "#78350f"},
    SPECIES_SAND: {"name": "Sand (Fine)", "color": "#38bdf8", "size": 10, "line": "#0c4a6e"},
    SPECIES_PASTE: {"name": "Cement Paste", "color": "#e2e8f0", "size": 7, "line": "#475569"},
}

REGIME_COLORS = {
    "slumping": "#60a5fa",
    "cascading": "#34d399",
    "centrifuging": "#f87171",
}


def _apply_dark_plotly_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent dark backgrounds and legible typography across all Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
    )
    return fig


def _blade_polyline(
    drum_radius: float,
    n_blades: int,
    blade_angle_deg: float,
    blade_length_ratio: float,
    theta: float,
) -> Tuple[list, list]:
    """Return NaN-separated x/y coordinates for all internal lifting blades."""
    anchors, tips, _ = compute_blade_segments(
        drum_radius, n_blades, blade_angle_deg, blade_length_ratio, theta
    )
    bx: list = []
    by: list = []
    for i in range(len(anchors)):
        bx.extend([float(anchors[i, 0]), float(tips[i, 0]), None])
        by.extend([float(anchors[i, 1]), float(tips[i, 1]), None])
    return bx, by


def build_drum_animation_figure(result: SimulationResult, compact: bool = False) -> go.Figure:
    """Build a Plotly animated 2D cross-section of the rotating concrete mixer.

    Uses a container-anchored title with generous top margin so the horizontal
    legend sits cleanly below the title and never overlaps it.
    """
    if result.frames is None:
        raise ValueError("SimulationResult must include recorded frames for animation.")

    cfg = result.config
    R = cfg.drum_radius
    frames_data = result.frames
    times = np.asarray(frames_data["times"])
    positions = np.asarray(frames_data["positions"])
    thetas = np.asarray(frames_data["thetas"])
    h_vals = np.asarray(frames_data["homogeneity"])
    species = np.asarray(frames_data["species"])

    # Static circular drum shell outline
    ang = np.linspace(0.0, 2.0 * np.pi, 180)
    shell_x = R * np.cos(ang)
    shell_y = R * np.sin(ang)

    # Slight visual reference marker ring
    outer_x = (R * 1.04) * np.cos(ang)
    outer_y = (R * 1.04) * np.sin(ang)

    sp_masks = {sp: np.where(species == sp)[0] for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE)}
    marker_scale = 0.78 if compact else 1.0

    # Trace order matters for frame updates:
    # 0: Outer rim (static), 1: Inner drum wall (static), 2: Blades (animated),
    # 3: Gravel, 4: Sand, 5: Cement paste
    bx0, by0 = _blade_polyline(R, cfg.n_blades, cfg.blade_angle_deg, cfg.blade_length_ratio, float(thetas[0]))
    p0 = positions[0]

    traces = [
        go.Scatter(
            x=outer_x,
            y=outer_y,
            mode="lines",
            line=dict(color=BORDER_COLOR, width=2),
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter(
            x=shell_x,
            y=shell_y,
            mode="lines",
            line=dict(color="#94a3b8", width=3.5 if compact else 4),
            fill="toself",
            fillcolor="rgba(15, 23, 42, 0.96)",
            name="Drum Wall",
            hoverinfo="skip",
            showlegend=False,
        ),
        go.Scatter(
            x=bx0,
            y=by0,
            mode="lines",
            line=dict(color="#fb7185", width=4 if compact else 5),
            name=f"Blades ({cfg.n_blades})",
            hoverinfo="skip",
        ),
    ]

    for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE):
        style = SPECIES_STYLE[sp]
        idx = sp_masks[sp]
        traces.append(
            go.Scatter(
                x=p0[idx, 0],
                y=p0[idx, 1],
                mode="markers",
                marker=dict(
                    size=max(4.5, style["size"] * marker_scale),
                    color=style["color"],
                    line=dict(color=style["line"], width=0.8),
                    opacity=0.94,
                ),
                name=style["name"],
                hoverinfo="skip",
            )
        )

    def _hud_annotation(t_val: float, h_val: float) -> dict:
        return dict(
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            text=f"<b>t = {t_val:4.2f} s</b> &nbsp;|&nbsp; <b>H(t) = {h_val:.3f}</b>",
            font=dict(size=11 if compact else 13, color="#f8fafc"),
            bgcolor="rgba(15, 23, 42, 0.90)",
            bordercolor="#475569",
            borderwidth=1,
            borderpad=4 if compact else 5,
        )

    # Fixed frame rate (no downsampling)
    plotly_frames = []
    slider_steps = []
    n_frames = len(times)
    frame_stride = 1
    frame_indices = list(range(n_frames))

    for fi in frame_indices:
        t_val = float(times[fi])
        h_val = float(h_vals[fi])
        pf = positions[fi]
        bx, by = _blade_polyline(
            R, cfg.n_blades, cfg.blade_angle_deg, cfg.blade_length_ratio, float(thetas[fi])
        )
        name = f"{fi}"
        frame_traces = [go.Scatter(x=bx, y=by)]
        for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE):
            idx = sp_masks[sp]
            frame_traces.append(go.Scatter(x=pf[idx, 0], y=pf[idx, 1]))

        plotly_frames.append(
            go.Frame(
                name=name,
                data=frame_traces,
                traces=[2, 3, 4, 5],
                layout=go.Layout(annotations=[_hud_annotation(t_val, h_val)]),
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                args=[
                    [name],
                    dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0),
                    ),
                ],
                label=f"{t_val:.1f}s",
            )
        )

    frame_ms = int(round(1000.0 / max(cfg.record_fps / frame_stride, 1.0)))
    lim = R * 1.12
    fig = go.Figure(data=traces, frames=plotly_frames)
    _apply_dark_plotly_theme(fig)
    title_text = (
        f"{cfg.flow_regime.title()} — {cfg.rpm:.0f} RPM | {cfg.tilt_deg:.0f}°"
        if compact
        else (
            f"2D Mixer Cross-Section — {cfg.rpm:.0f} RPM | Tilt {cfg.tilt_deg:.0f}° | "
            f"{cfg.n_blades} Blades ({cfg.blade_angle_deg:+.0f}°) | {cfg.flow_regime.title()}"
        )
    )
    fig.update_layout(
        height=440 if compact else 590,
        margin=dict(l=14, r=14, t=84 if compact else 94, b=78 if compact else 88),
        title=dict(
            text=title_text,
            x=0.5,
            xanchor="center",
            y=0.97,
            yref="container",
            yanchor="top",
            font=dict(size=13 if compact else 14, color="#f8fafc"),
        ),
        xaxis=dict(
            range=[-lim, lim],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            range=[-lim, lim],
            scaleanchor="x",
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=10 if compact else 11, color="#e2e8f0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        annotations=[_hud_annotation(float(times[0]), float(h_vals[0]))],
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.04,
                xanchor="left",
                yanchor="top",
                pad=dict(r=6, t=6),
                showactive=False,
                bgcolor=SURFACE_COLOR,
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=11 if compact else 12),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=frame_ms, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                                mode="immediate",
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.28 if compact else 0.20,
                y=-0.04,
                len=0.72 if compact else 0.80,
                xanchor="left",
                yanchor="top",
                pad=dict(t=6, b=4),
                currentvalue=dict(
                    prefix="Time: ",
                    visible=True,
                    font=dict(size=11 if compact else 12, color=MUTED_TEXT),
                ),
                steps=slider_steps,
                bgcolor=SURFACE_COLOR,
                bordercolor="#475569",
            )
        ],
    )
    return fig


def build_homogeneity_figure(result: SimulationResult) -> go.Figure:
    """Build the Homogeneity Index H(t) vs. Time chart with 90% target line."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.homogeneity,
            mode="lines",
            name="Homogeneity H(t)",
            line=dict(color="#34d399", width=3),
            fill="tozeroy",
            fillcolor="rgba(52, 211, 153, 0.14)",
            hovertemplate="t = %{x:.2f} s<br>H = %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(
        y=0.90,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="90% Target (H = 0.90)",
        annotation_position="bottom right",
        annotation_font=dict(color="#fbbf24", size=11),
    )

    if result.time_to_90_s is not None:
        fig.add_vline(
            x=result.time_to_90_s,
            line_dash="dot",
            line_color="#38bdf8",
        )
        fig.add_annotation(
            x=result.time_to_90_s,
            y=0.90,
            text=f"t₉₀ = {result.time_to_90_s:.2f}s",
            showarrow=True,
            arrowhead=2,
            ax=24,
            ay=-28,
            font=dict(color="#38bdf8", size=11),
            bgcolor="rgba(15, 23, 42, 0.90)",
            bordercolor="#334155",
            borderwidth=1,
        )

    _apply_dark_plotly_theme(fig)
    fig.update_layout(
        height=275,
        margin=dict(l=48, r=20, t=52, b=40),
        title=dict(
            text="Homogeneity Index H(t) vs. Time",
            x=0.5,
            xanchor="center",
            y=0.95,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(title="Time [s]", gridcolor=GRID_COLOR),
        yaxis=dict(title="H(t)", range=[0.0, 1.04], gridcolor=GRID_COLOR),
        showlegend=False,
    )
    return fig


def build_energy_figure(result: SimulationResult) -> go.Figure:
    """Build mechanical power and cumulative energy vs. time dual-axis chart."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.cumulative_energy_j,
            mode="lines",
            name="Cumulative Energy [J]",
            line=dict(color="#a78bfa", width=2.5),
            hovertemplate="t = %{x:.2f} s<br>E = %{y:.1f} J<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=result.times,
            y=result.power_w,
            mode="lines",
            name="Shaft Power [W]",
            line=dict(color="#fb923c", width=1.6),
            opacity=0.84,
            hovertemplate="t = %{x:.2f} s<br>P = %{y:.1f} W<extra></extra>",
        ),
        secondary_y=True,
    )
    _apply_dark_plotly_theme(fig)
    fig.update_layout(
        height=280,
        margin=dict(l=52, r=52, t=78, b=40),
        title=dict(
            text="Mechanical Energy & Shaft Power vs. Time",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#e2e8f0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(title="Time [s]", gridcolor=GRID_COLOR),
    )
    fig.update_yaxes(title_text="Energy [J]", secondary_y=False, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Power [W]", secondary_y=True, showgrid=False)
    return fig


def _split_particle_counts(total_particles: int) -> Tuple[int, int, int]:
    """Split a total particle count into (gravel, sand, paste) using default mix ratios."""
    n_total = max(60, int(total_particles))
    n_gravel = max(12, int(round(n_total * 0.20)))
    n_sand = max(20, int(round(n_total * 0.35)))
    n_paste = max(20, n_total - n_gravel - n_sand)
    return n_gravel, n_sand, n_paste


def build_side_by_side_animation_figure(regime_results: Dict[str, SimulationResult]) -> go.Figure:
    """Build a single 1x3 Plotly figure animating all three flow regimes in sync.

    A single Play button and time slider drive all three drums simultaneously so
    their mixing evolution can be compared frame-for-frame.
    """
    labels = list(regime_results.keys())
    results = [regime_results[k] for k in labels]
    if not results or any(r.frames is None for r in results):
        raise ValueError("All SimulationResults must include recorded frames.")

    fig = make_subplots(
        rows=1,
        cols=len(results),
        subplot_titles=[
            f"{lbl}  (Fr={r.froude_number:.2f})" for lbl, r in zip(labels, results)
        ],
        horizontal_spacing=0.04,
    )

    ang = np.linspace(0.0, 2.0 * np.pi, 140)
    animated_trace_indices = []
    per_panel_data = []

    for col_idx, res in enumerate(results, start=1):
        cfg = res.config
        R = cfg.drum_radius
        frames_data = res.frames
        times = np.asarray(frames_data["times"])
        positions = np.asarray(frames_data["positions"])
        thetas = np.asarray(frames_data["thetas"])
        h_vals = np.asarray(frames_data["homogeneity"])
        species = np.asarray(frames_data["species"])
        sp_masks = {sp: np.where(species == sp)[0] for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE)}

        # Static outer ring & drum shell
        fig.add_trace(
            go.Scatter(
                x=(R * 1.04) * np.cos(ang),
                y=(R * 1.04) * np.sin(ang),
                mode="lines",
                line=dict(color=BORDER_COLOR, width=1.8),
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(
                x=R * np.cos(ang),
                y=R * np.sin(ang),
                mode="lines",
                line=dict(color="#94a3b8", width=3.5),
                fill="toself",
                fillcolor="rgba(15, 23, 42, 0.96)",
                hoverinfo="skip",
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )

        # Animated blades trace
        bx0, by0 = _blade_polyline(R, cfg.n_blades, cfg.blade_angle_deg, cfg.blade_length_ratio, float(thetas[0]))
        fig.add_trace(
            go.Scatter(
                x=bx0,
                y=by0,
                mode="lines",
                line=dict(color="#fb7185", width=4),
                name="Lifting Blades",
                hoverinfo="skip",
                showlegend=(col_idx == 1),
            ),
            row=1,
            col=col_idx,
        )
        animated_trace_indices.append(len(fig.data) - 1)

        # Animated particle species traces
        p0 = positions[0]
        for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE):
            style = SPECIES_STYLE[sp]
            idx = sp_masks[sp]
            fig.add_trace(
                go.Scatter(
                    x=p0[idx, 0],
                    y=p0[idx, 1],
                    mode="markers",
                    marker=dict(
                        size=max(4.5, style["size"] * 0.78),
                        color=style["color"],
                        line=dict(color=style["line"], width=0.7),
                        opacity=0.94,
                    ),
                    name=style["name"],
                    hoverinfo="skip",
                    showlegend=(col_idx == 1),
                ),
                row=1,
                col=col_idx,
            )
            animated_trace_indices.append(len(fig.data) - 1)

        per_panel_data.append((cfg, R, times, positions, thetas, h_vals, sp_masks))

    # Synchronized fixed frame rate across all 3 simulations (no downsampling)
    n_frames = min(len(p[2]) for p in per_panel_data)
    frame_stride = 1
    frame_indices = list(range(n_frames))

    base_annotations = [ann.to_plotly_json() for ann in (fig.layout.annotations or ())]

    def _time_hud_annotation(t_val: float) -> dict:
        return dict(
            x=0.01,
            y=0.97,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            text=f"<b>t = {t_val:4.2f} s</b>",
            font=dict(size=12, color="#f8fafc"),
            bgcolor="rgba(15, 23, 42, 0.90)",
            bordercolor="#475569",
            borderwidth=1,
            borderpad=4,
        )

    plotly_frames = []
    slider_steps = []
    ref_times = per_panel_data[0][2]

    for fi in frame_indices:
        t_val = float(ref_times[fi])
        frame_traces = []
        for cfg, R, times, positions, thetas, h_vals, sp_masks in per_panel_data:
            pf = positions[fi]
            bx, by = _blade_polyline(
                R, cfg.n_blades, cfg.blade_angle_deg, cfg.blade_length_ratio, float(thetas[fi])
            )
            frame_traces.append(go.Scatter(x=bx, y=by))
            for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE):
                idx = sp_masks[sp]
                frame_traces.append(go.Scatter(x=pf[idx, 0], y=pf[idx, 1]))

        name = f"{fi}"
        plotly_frames.append(
            go.Frame(
                name=name,
                data=frame_traces,
                traces=animated_trace_indices,
                layout=go.Layout(annotations=base_annotations + [_time_hud_annotation(t_val)]),
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                args=[
                    [name],
                    dict(
                        mode="immediate",
                        frame=dict(duration=0, redraw=True),
                        transition=dict(duration=0),
                    ),
                ],
                label=f"{t_val:.1f}s",
            )
        )

    fig.frames = plotly_frames
    _apply_dark_plotly_theme(fig)

    frame_ms = int(round(1000.0 / max(results[0].config.record_fps / frame_stride, 1.0)))
    lim = max(r.config.drum_radius for r in results) * 1.12
    for col_idx in range(1, len(results) + 1):
        xref = "x" if col_idx == 1 else f"x{col_idx}"
        fig.update_xaxes(range=[-lim, lim], showgrid=False, zeroline=False, showticklabels=False, row=1, col=col_idx)
        fig.update_yaxes(
            range=[-lim, lim],
            scaleanchor=xref,
            scaleratio=1,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            row=1,
            col=col_idx,
        )

    fig.update_layout(
        height=490,
        margin=dict(l=14, r=14, t=96, b=86),
        title=dict(
            text="Synchronized Flow-Regime Playback — Play All Together",
            x=0.5,
            xanchor="center",
            y=0.97,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#e2e8f0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        annotations=base_annotations + [_time_hud_annotation(float(ref_times[0]))],
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.03,
                xanchor="left",
                yanchor="top",
                pad=dict(r=8, t=6),
                showactive=False,
                bgcolor=SURFACE_COLOR,
                bordercolor="#475569",
                font=dict(color="#f8fafc", size=12),
                buttons=[
                    dict(
                        label="▶ Play All",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=frame_ms, redraw=True),
                                transition=dict(duration=0),
                                fromcurrent=True,
                                mode="immediate",
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0),
                                mode="immediate",
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                x=0.17,
                y=-0.03,
                len=0.83,
                xanchor="left",
                yanchor="top",
                pad=dict(t=6, b=4),
                currentvalue=dict(
                    prefix="Time: ",
                    visible=True,
                    font=dict(size=12, color=MUTED_TEXT),
                ),
                steps=slider_steps,
                bgcolor=SURFACE_COLOR,
                bordercolor="#475569",
            )
        ],
    )
    return fig


def build_regime_comparison_figure(regime_results: Dict[str, SimulationResult]) -> go.Figure:
    """Overlay H(t) curves for Slumping, Cascading (Optimal), and Centrifuging regimes."""
    fig = go.Figure()
    color_map = {
        "slumping": REGIME_COLORS["slumping"],
        "cascading": REGIME_COLORS["cascading"],
        "centrifuging": REGIME_COLORS["centrifuging"],
    }
    for label, res in regime_results.items():
        color = color_map.get(res.flow_regime, "#e2e8f0")
        fig.add_trace(
            go.Scatter(
                x=res.times,
                y=res.homogeneity,
                mode="lines",
                name=f"{label} (Fr={res.froude_number:.2f}, H={res.final_homogeneity:.3f})",
                line=dict(color=color, width=3),
                hovertemplate=f"{label}<br>t = %{{x:.2f}} s<br>H = %{{y:.3f}}<extra></extra>",
            )
        )

    fig.add_hline(
        y=0.90,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="90% Target (H = 0.90)",
        annotation_position="bottom right",
        annotation_font=dict(color="#fbbf24", size=11),
    )

    _apply_dark_plotly_theme(fig)
    fig.update_layout(
        height=340,
        margin=dict(l=52, r=24, t=78, b=44),
        title=dict(
            text="Homogeneity Index H(t) Comparison Across Flow Regimes",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#e2e8f0"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(title="Time [s]", gridcolor=GRID_COLOR),
        yaxis=dict(title="Homogeneity Index H(t)", range=[0.0, 1.04], gridcolor=GRID_COLOR),
    )
    return fig


def build_analytics_figures(df: pd.DataFrame, best_row: pd.Series) -> Dict[str, go.Figure]:
    """Build the four interactive analytics figures from mixer_results.csv."""
    figs: Dict[str, go.Figure] = {}

    # 1. Heatmap: RPM vs. Drum Tilt Angle (mean final homogeneity)
    piv_rt = df.pivot_table(
        index="tilt_deg", columns="rpm", values="final_homogeneity", aggfunc="mean"
    ).sort_index(ascending=True)
    fig_rt = go.Figure(
        data=go.Heatmap(
            z=piv_rt.values,
            x=[f"{c:.0f}" for c in piv_rt.columns],
            y=[f"{r:.0f}°" for r in piv_rt.index],
            colorscale="Viridis",
            zmin=max(0.0, float(df["final_homogeneity"].min())),
            zmax=min(1.0, max(0.95, float(df["final_homogeneity"].max()))),
            text=np.round(piv_rt.values, 3),
            texttemplate="%{text:.3f}",
            colorbar=dict(title="Mean H"),
            hovertemplate="RPM: %{x}<br>Tilt: %{y}<br>Mean H: %{z:.4f}<extra></extra>",
        )
    )
    _apply_dark_plotly_theme(fig_rt)
    fig_rt.update_layout(
        height=380,
        margin=dict(l=56, r=20, t=58, b=48),
        title=dict(
            text="RPM vs. Drum Tilt Angle — Mean Final Homogeneity",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis_title="Drum Rotation Speed [RPM]",
        yaxis_title="Drum Tilt Angle",
    )
    figs["heatmap_rpm_tilt"] = fig_rt

    # 2. Heatmap: Blade Count vs. Blade Pitch Angle (mean final homogeneity)
    piv_bb = df.pivot_table(
        index="n_blades", columns="blade_angle_deg", values="final_homogeneity", aggfunc="mean"
    ).sort_index(ascending=True)
    fig_bb = go.Figure(
        data=go.Heatmap(
            z=piv_bb.values,
            x=[f"{c:+.0f}°" for c in piv_bb.columns],
            y=[f"{int(r)} blades" for r in piv_bb.index],
            colorscale="Plasma",
            zmin=max(0.0, float(df["final_homogeneity"].min())),
            zmax=min(1.0, max(0.95, float(df["final_homogeneity"].max()))),
            text=np.round(piv_bb.values, 3),
            texttemplate="%{text:.3f}",
            colorbar=dict(title="Mean H"),
            hovertemplate="Pitch: %{x}<br>%{y}<br>Mean H: %{z:.4f}<extra></extra>",
        )
    )
    _apply_dark_plotly_theme(fig_bb)
    fig_bb.update_layout(
        height=380,
        margin=dict(l=76, r=20, t=58, b=48),
        title=dict(
            text="Blade Count vs. Pitch Angle — Mean Final Homogeneity",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis_title="Blade Mounting Pitch Angle",
        yaxis_title="Blade Count",
    )
    figs["heatmap_blades"] = fig_bb

    # 3. Scatter: RPM vs. Final Homogeneity colored by flow regime
    fig_rpm = go.Figure()
    for regime in ("slumping", "cascading", "centrifuging"):
        sub = df[df["flow_regime"] == regime]
        if sub.empty:
            continue
        marker_sizes = 8.0 + 14.0 * sub["energy_score"].fillna(0.5).clip(0.0, 1.0)
        fig_rpm.add_trace(
            go.Scatter(
                x=sub["rpm"],
                y=sub["final_homogeneity"],
                mode="markers",
                name=regime.title(),
                marker=dict(
                    size=marker_sizes,
                    color=REGIME_COLORS.get(regime, "#94a3b8"),
                    opacity=0.82,
                    line=dict(color=BG_COLOR, width=0.6),
                ),
                customdata=np.column_stack(
                    [sub["tilt_deg"], sub["n_blades"], sub["blade_angle_deg"], sub["energy_score"], sub["overall_score"]]
                ),
                hovertemplate=(
                    "RPM: %{x:.0f} | H: %{y:.4f}<br>"
                    "Tilt: %{customdata[0]:.0f}° | Blades: %{customdata[1]:.0f} (%{customdata[2]:+.0f}°)<br>"
                    "Energy Score: %{customdata[3]:.3f} | Overall: %{customdata[4]:.3f}"
                    "<extra>" + regime.title() + "</extra>"
                ),
            )
        )
    fig_rpm.add_trace(
        go.Scatter(
            x=[best_row["rpm"]],
            y=[best_row["final_homogeneity"]],
            mode="markers",
            name="#1 Optimal",
            marker=dict(
                symbol="star",
                size=19,
                color="#facc15",
                line=dict(color=BG_COLOR, width=1.4),
            ),
            hovertemplate=(
                "<b>#1 OPTIMAL</b><br>RPM: %{x:.0f} | H: %{y:.4f}<br>"
                f"Tilt: {best_row['tilt_deg']:.0f}° | {int(best_row['n_blades'])} blades ({best_row['blade_angle_deg']:+.0f}°)"
                "<extra></extra>"
            ),
        )
    )
    _apply_dark_plotly_theme(fig_rpm)
    fig_rpm.update_layout(
        height=410,
        margin=dict(l=56, r=20, t=78, b=48),
        title=dict(
            text="RPM vs. Final Homogeneity (marker size = Energy Score)",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(title="Drum Rotation Speed [RPM]", gridcolor=GRID_COLOR),
        yaxis=dict(title="Final Homogeneity Index H", gridcolor=GRID_COLOR),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    figs["scatter_rpm"] = fig_rpm

    # 4. Froude Number Regime Chart
    fig_fr = go.Figure()
    max_fr = max(1.15, float(df["froude_number"].max()) * 1.06)
    fig_fr.add_vrect(
        x0=0.0,
        x1=0.10,
        fillcolor="rgba(96, 165, 250, 0.12)",
        line_width=0,
        annotation_text="Slumping",
        annotation_position="top left",
        annotation_font=dict(color="#93c5fd", size=11),
    )
    fig_fr.add_vrect(
        x0=0.10,
        x1=0.75,
        fillcolor="rgba(52, 211, 153, 0.09)",
        line_width=0,
        annotation_text="Cascading",
        annotation_position="top",
        annotation_font=dict(color="#6ee7b7", size=11),
    )
    fig_fr.add_vrect(
        x0=0.75,
        x1=max_fr,
        fillcolor="rgba(248, 113, 113, 0.12)",
        line_width=0,
        annotation_text="Centrifuging",
        annotation_position="top right",
        annotation_font=dict(color="#fca5a5", size=11),
    )

    for nb in sorted(df["n_blades"].unique()):
        sub = df[df["n_blades"] == nb]
        fig_fr.add_trace(
            go.Scatter(
                x=sub["froude_number"],
                y=sub["final_homogeneity"],
                mode="markers",
                name=f"{int(nb)} Blades",
                marker=dict(size=9, opacity=0.84),
                customdata=np.column_stack([sub["rpm"], sub["tilt_deg"], sub["blade_angle_deg"], sub["flow_regime"]]),
                hovertemplate=(
                    "Fr: %{x:.3f} | H: %{y:.4f}<br>"
                    "RPM: %{customdata[0]:.0f} | Tilt: %{customdata[1]:.0f}° | Pitch: %{customdata[2]:+.0f}°<br>"
                    "Regime: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    fig_fr.add_trace(
        go.Scatter(
            x=[best_row["froude_number"]],
            y=[best_row["final_homogeneity"]],
            mode="markers",
            name="#1 Optimal",
            marker=dict(symbol="star", size=18, color="#facc15", line=dict(color=BG_COLOR, width=1.4)),
            hoverinfo="skip",
        )
    )
    _apply_dark_plotly_theme(fig_fr)
    fig_fr.update_layout(
        height=410,
        margin=dict(l=56, r=20, t=78, b=48),
        title=dict(
            text="Froude Number Flow Regimes vs. Final Homogeneity",
            x=0.5,
            xanchor="center",
            y=0.96,
            yref="container",
            yanchor="top",
            font=dict(size=14, color="#f8fafc"),
        ),
        xaxis=dict(title="Effective Froude Number Fr = ω²R / g_eff", range=[0.0, max_fr], gridcolor=GRID_COLOR),
        yaxis=dict(title="Final Homogeneity Index H", gridcolor=GRID_COLOR),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    figs["froude_regimes"] = fig_fr

    return figs


@st.cache_data(show_spinner=False)
def load_results_csv(path_str: str) -> Optional[pd.DataFrame]:
    p = Path(path_str)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    return df


@st.cache_data(show_spinner=False)
def cached_sandbox_sim(
    rpm: float,
    tilt_deg: float,
    n_blades: int,
    blade_angle_deg: float,
    slump_mm: float,
    duration_s: float,
    n_particles: int = 320,
) -> SimulationResult:
    n_gravel, n_sand, n_paste = _split_particle_counts(n_particles)
    cfg = MixerConfig(
        rpm=rpm,
        tilt_deg=tilt_deg,
        n_blades=n_blades,
        blade_angle_deg=blade_angle_deg,
        slump_mm=slump_mm,
        duration_s=duration_s,
        n_gravel=n_gravel,
        n_sand=n_sand,
        n_paste=n_paste,
        record_fps=30.0,
    )
    return run_simulation(cfg, record_frames=True)


def _apply_preset(rpm: float, tilt: float, n_blades: int, blade_angle: float, slump: float = 100.0) -> None:
    st.session_state["ctrl_rpm"] = float(rpm)
    st.session_state["ctrl_tilt"] = float(tilt)
    st.session_state["ctrl_blades"] = int(n_blades)
    st.session_state["ctrl_blade_angle"] = float(blade_angle)
    st.session_state["ctrl_slump"] = float(slump)


def main() -> None:
    st.set_page_config(
        page_title="Concrete Mixer Drum Optimizer",
        page_icon="🏗️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
        div[data-testid="stMetric"] {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 10px;
            padding: 12px 14px;
            color: #f8fafc;
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricLabel"] div {
            color: #cbd5e1 !important;
            font-size: 0.82rem;
            font-weight: 500;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] div {
            color: #f8fafc !important;
            font-size: 1.35rem;
            font-weight: 600;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.84rem;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    results_df = load_results_csv(str(RESULTS_CSV))

    st.title("Concrete Mixer Drum Optimizer")
    st.caption(
        "2D Soft-Sphere DEM particle physics simulation (320 gravel, sand & cement paste particles) "
        "with multi-species Lacey Homogeneity Index optimization."
    )

    if results_df is not None:
        best = results_df.iloc[0]
        t90_display = f"{best['time_to_90_s']:.2f} s" if pd.notna(best["time_to_90_s"]) else "—"
        st.markdown("##### #1 Optimal Configuration (from `mixer_results.csv`)")
        k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
        k1.metric("Optimal RPM", f"{best['rpm']:.0f} RPM")
        k2.metric("Drum Tilt", f"{best['tilt_deg']:.0f}°")
        k3.metric("Blades", f"{int(best['n_blades'])}")
        k4.metric("Blade Pitch", f"{best['blade_angle_deg']:+.0f}°")
        k5.metric("Final H", f"{best['final_homogeneity']:.3f}")
        k6.metric("Time to 90%", t90_display)
        k7.metric("Regime / E-Score", f"{str(best['flow_regime']).title()} · {best['energy_score']:.2f}")
        default_rpm = float(best["rpm"])
        default_tilt = float(best["tilt_deg"])
        default_blades = int(best["n_blades"])
        default_angle = float(best["blade_angle_deg"])
    else:
        best = None
        default_rpm, default_tilt, default_blades, default_angle = 26.0, 25.0, 2, -30.0
        st.warning(
            "`mixer_results.csv` was not found. Run `python optimize_mixer.py` to populate the "
            "optimization analytics dashboard. The interactive 2D simulation sandbox still works below."
        )

    # Initialize session state controls once
    if "ctrl_rpm" not in st.session_state:
        _apply_preset(default_rpm, default_tilt, default_blades, default_angle, 100.0)
        st.session_state["ctrl_duration"] = 8.0
        st.session_state["ctrl_particles"] = 320

    # Sidebar Controls
    with st.sidebar:
        st.header("Sandbox Controls")
        st.caption("Quick Presets")
        p1, p2, p3 = st.columns(3)
        if p1.button("Optimal", use_container_width=True):
            _apply_preset(default_rpm, default_tilt, default_blades, default_angle, 100.0)
        if p2.button("Slumping", use_container_width=True):
            _apply_preset(8.0, 15.0, 3, 0.0, 100.0)
        if p3.button("Centrifuge", use_container_width=True):
            _apply_preset(38.0, 40.0, 3, 20.0, 100.0)

        st.divider()
        rpm = st.slider("Drum Speed (RPM)", 6.0, 45.0, step=1.0, key="ctrl_rpm")
        tilt_deg = st.slider("Drum Tilt Angle (°)", 10.0, 50.0, step=1.0, key="ctrl_tilt")
        n_blades = st.select_slider("Internal Lifting Blades", options=[2, 3, 4], key="ctrl_blades")
        blade_angle_deg = st.slider("Blade Pitch Angle (°)", -45.0, 45.0, step=5.0, key="ctrl_blade_angle")
        slump_mm = st.slider(
            "Concrete Slump (mm)",
            25.0,
            225.0,
            step=5.0,
            key="ctrl_slump",
            help="Lower slump = stiffer/more cohesive paste; higher slump = wetter/more fluid.",
        )
        n_particles = st.slider(
            "Total Particles",
            120,
            500,
            step=20,
            key="ctrl_particles",
            help="Preserves 20% gravel / 35% sand / 45% paste ratio. Higher counts increase fill level and runtime.",
        )
        duration_s = st.slider("Simulation Duration (s)", 4.0, 15.0, step=1.0, key="ctrl_duration")

        run_clicked = st.button("▶ Run Simulation", type="primary", use_container_width=True)
        st.caption("Click **Run Simulation** after adjusting sliders to recompute the DEM physics.")

    # Track active simulation parameters
    if "active_sim_params" not in st.session_state or run_clicked:
        st.session_state["active_sim_params"] = (
            float(rpm),
            float(tilt_deg),
            int(n_blades),
            float(blade_angle_deg),
            float(slump_mm),
            float(duration_s),
            int(n_particles),
        )

    tab_sim, tab_compare, tab_analytics = st.tabs(
        ["2D Simulation Sandbox", "Side-by-Side Regime Comparison", "Optimization Sweep Analytics"]
    )

    with tab_sim:
        s_rpm, s_tilt, s_nb, s_ba, s_slump, s_dur, s_npart = st.session_state["active_sim_params"]
        with st.spinner("Running 2D DEM concrete mixer simulation..."):
            sim_result = cached_sandbox_sim(s_rpm, s_tilt, s_nb, s_ba, s_slump, s_dur, s_npart)

        col_left, col_right = st.columns([1.15, 1.0], gap="large")
        with col_left:
            anim_fig = build_drum_animation_figure(sim_result)
            st.plotly_chart(anim_fig, use_container_width=True)

        with col_right:
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Final H",
                f"{sim_result.final_homogeneity:.3f}",
                f"{sim_result.final_homogeneity - sim_result.initial_homogeneity:+.3f}",
            )
            m2.metric("Froude Fr", f"{sim_result.froude_number:.3f}", sim_result.flow_regime.title())
            t90_txt = f"{sim_result.time_to_90_s:.2f} s" if sim_result.time_to_90_s is not None else "Not reached"
            m3.metric("Time to 90% H", t90_txt)

            m4, m5, m6 = st.columns(3)
            m4.metric("Total Energy", f"{sim_result.total_energy_j:.1f} J")
            m5.metric("Avg Torque", f"{sim_result.avg_torque_nm:.1f} N·m")
            m6.metric("Particles", f"{sim_result.particle_count_end}")

            st.plotly_chart(build_homogeneity_figure(sim_result), use_container_width=True)
            st.plotly_chart(build_energy_figure(sim_result), use_container_width=True)

    with tab_compare:
        st.markdown(
            "Visually compare all three granular flow regimes side by side at identical duration and slump: "
            "**Slumping** (8 RPM / 15°), **Cascading (Optimal)** (from sweep), and **Centrifuging** (38 RPM / 40°)."
        )
        cc1, cc2, cc3 = st.columns([1.0, 1.0, 1.2])
        cmp_duration = cc1.slider("Comparison Duration (s)", 4.0, 10.0, value=6.0, step=1.0, key="cmp_duration")
        cmp_slump = cc2.slider("Comparison Slump (mm)", 25.0, 225.0, value=100.0, step=5.0, key="cmp_slump")
        cc3.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        cmp_run = cc3.button("▶ Run Side-by-Side Comparison", type="primary", use_container_width=True)

        if cmp_run:
            st.session_state["active_compare_params"] = (float(cmp_duration), float(cmp_slump))

        if "active_compare_params" not in st.session_state:
            st.info(
                "Click **▶ Run Side-by-Side Comparison** above to simulate and animate "
                "Slumping, Cascading (Optimal), and Centrifuging regimes together."
            )
        else:
            c_dur, c_slump = st.session_state["active_compare_params"]
            regime_specs = [
                ("Slumping (8 RPM / 15°)", 8.0, 15.0, 3, 0.0),
                (
                    f"Cascading Optimal ({default_rpm:.0f} RPM / {default_tilt:.0f}°)",
                    default_rpm,
                    default_tilt,
                    default_blades,
                    default_angle,
                ),
                ("Centrifuging (38 RPM / 40°)", 38.0, 40.0, 3, 20.0),
            ]
            regime_results: Dict[str, SimulationResult] = {}
            with st.spinner("Running 3 flow-regime simulations for comparison..."):
                for label, r_rpm, r_tilt, r_nb, r_ba in regime_specs:
                    regime_results[label] = cached_sandbox_sim(r_rpm, r_tilt, r_nb, r_ba, c_slump, c_dur, int(n_particles))

            cols = st.columns(3, gap="medium")
            for col, (label, res) in zip(cols, regime_results.items()):
                with col:
                    st.caption(f"**{label}**")
                    t90_cmp = f"{res.time_to_90_s:.2f} s" if res.time_to_90_s is not None else "—"
                    mc1, mc2 = st.columns(2)
                    mc1.metric("Final H", f"{res.final_homogeneity:.3f}", f"Fr = {res.froude_number:.2f}")
                    mc2.metric("t₉₀ / Energy", t90_cmp, f"{res.total_energy_j / 1000.0:.1f} kJ")

            st.plotly_chart(build_side_by_side_animation_figure(regime_results), use_container_width=True)
            st.plotly_chart(build_regime_comparison_figure(regime_results), use_container_width=True)

    with tab_analytics:
        if results_df is None or best is None:
            st.info("Run `python optimize_mixer.py` to generate `mixer_results.csv` and unlock sweep analytics.")
        else:
            f1, f2, f3 = st.columns(3)
            sel_blades = f1.multiselect(
                "Filter Blade Count",
                options=sorted(int(v) for v in results_df["n_blades"].unique()),
                default=sorted(int(v) for v in results_df["n_blades"].unique()),
            )
            sel_angles = f2.multiselect(
                "Filter Blade Pitch (°)",
                options=sorted(float(v) for v in results_df["blade_angle_deg"].unique()),
                default=sorted(float(v) for v in results_df["blade_angle_deg"].unique()),
            )
            sel_tilts = f3.multiselect(
                "Filter Drum Tilt (°)",
                options=sorted(float(v) for v in results_df["tilt_deg"].unique()),
                default=sorted(float(v) for v in results_df["tilt_deg"].unique()),
            )

            filtered = results_df[
                results_df["n_blades"].isin(sel_blades)
                & results_df["blade_angle_deg"].isin(sel_angles)
                & results_df["tilt_deg"].isin(sel_tilts)
            ]
            if filtered.empty:
                st.warning("No trials match the current filter selection.")
            else:
                figs = build_analytics_figures(filtered, filtered.iloc[0])
                c1, c2 = st.columns(2)
                c1.plotly_chart(figs["heatmap_rpm_tilt"], use_container_width=True)
                c2.plotly_chart(figs["heatmap_blades"], use_container_width=True)

                c3, c4 = st.columns(2)
                c3.plotly_chart(figs["scatter_rpm"], use_container_width=True)
                c4.plotly_chart(figs["froude_regimes"], use_container_width=True)

                st.subheader("Full Optimization Sweep Results")
                st.dataframe(filtered, use_container_width=True, height=340)
                st.download_button(
                    label="Download Filtered CSV",
                    data=filtered.to_csv(index=False).encode("utf-8"),
                    file_name="mixer_results_filtered.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
