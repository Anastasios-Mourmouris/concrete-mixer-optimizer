"""Vectorized 2D Discrete Element Method (DEM) concrete mixer drum simulation.

Models three distinct concrete constituents inside a rotating circular drum with
internal lifting blades:
  - Species 0: Coarse aggregate (gravel) — largest radius & density
  - Species 1: Fine aggregate (sand)     — medium radius & density
  - Species 2: Cement/water paste        — smallest radius, viscous cohesion

Physics include effective gravity scaled by drum tilt, axial rear-bulkhead drag,
soft-sphere spring-dashpot normal repulsion, regularized Coulomb tangential
friction with particle spin, rotating capsule blades, and slump-dependent paste
liquid-bridge cohesion/viscosity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree


G_ACCEL = 9.81
SPECIES_GRAVEL = 0
SPECIES_SAND = 1
SPECIES_PASTE = 2
SPECIES_NAMES = ("Gravel", "Sand", "Cement Paste")


def classify_regime(froude_number: float) -> str:
    """Classify drum granular flow regime from the Froude number."""
    if froude_number < 0.10:
        return "slumping"
    if froude_number < 0.75:
        return "cascading"
    return "centrifuging"


def compute_froude_number(rpm: float, drum_radius: float, tilt_deg: float) -> float:
    """Compute effective Froude number Fr = (omega^2 * R) / g_eff."""
    omega = rpm * (2.0 * np.pi / 60.0)
    g_eff = max(G_ACCEL * np.cos(np.radians(tilt_deg)), 1e-6)
    return float((omega * omega * drum_radius) / g_eff)


def compute_blade_segments(
    drum_radius: float,
    n_blades: int,
    blade_angle_deg: float,
    blade_length_ratio: float,
    theta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return blade anchor points A, tip points B, and unit directions d.

    Parameters
    ----------
    drum_radius : float
        Inner drum radius [m].
    n_blades : int
        Number of equally spaced internal lifting blades.
    blade_angle_deg : float
        Mounting pitch angle relative to inward radial direction [deg].
        Positive tilts forward (scooping) in the CCW rotation direction;
        negative tilts backward (trailing).
    blade_length_ratio : float
        Blade length divided by drum radius.
    theta : float
        Current drum rotation angle [rad].

    Returns
    -------
    anchors : ndarray, shape (n_blades, 2)
    tips : ndarray, shape (n_blades, 2)
    directions : ndarray, shape (n_blades, 2)
    """
    if n_blades <= 0:
        empty = np.zeros((0, 2), dtype=np.float64)
        return empty, empty, empty

    k = np.arange(n_blades, dtype=np.float64)
    phi = k * (2.0 * np.pi / n_blades) + theta
    cos_p = np.cos(phi)
    sin_p = np.sin(phi)

    anchors = np.column_stack((drum_radius * cos_p, drum_radius * sin_p))

    u_in = np.column_stack((-cos_p, -sin_p))
    u_tan = np.column_stack((-sin_p, cos_p))

    alpha = np.radians(blade_angle_deg)
    directions = np.cos(alpha) * u_in + np.sin(alpha) * u_tan

    blade_length = drum_radius * blade_length_ratio
    tips = anchors + blade_length * directions
    return anchors, tips, directions


def compute_homogeneity_index(
    pos: np.ndarray,
    species: np.ndarray,
    drum_radius: float,
    grid_n: int = 6,
) -> float:
    """Compute multi-species Lacey Mixing Index H in [0, 1] over a spatial grid.

    Divides [-R, R] x [-R, R] into ``grid_n x grid_n`` sectors and compares
    the particle-weighted variance of each species' local fraction against the
    completely segregated variance S0^2 and the finite-sample random-mix
    variance SR^2. Unmixed pockets and size segregation lower H toward 0.
    """
    n_total = len(species)
    if n_total == 0:
        return 0.0

    # Map positions into [0, grid_n - 1]
    cell_size = (2.0 * drum_radius) / grid_n
    ix = np.clip(((pos[:, 0] + drum_radius) / cell_size).astype(np.int64), 0, grid_n - 1)
    iy = np.clip(((pos[:, 1] + drum_radius) / cell_size).astype(np.int64), 0, grid_n - 1)
    cell_id = iy * grid_n + ix
    n_cells = grid_n * grid_n

    counts_per_cell = np.bincount(cell_id, minlength=n_cells).astype(np.float64)
    occupied = counts_per_cell > 0.0
    k_occ = int(np.sum(occupied))
    if k_occ <= 1:
        return 0.0

    n_occ = counts_per_cell[occupied]
    cell_weights = n_occ / float(n_total)
    sr_factor = min(0.5, float(k_occ) / float(n_total))

    species_indices: List[float] = []
    for sp in (SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE):
        sp_mask = species == sp
        n_sp = int(np.sum(sp_mask))
        if n_sp == 0 or n_sp == n_total:
            continue
        p_global = float(n_sp) / float(n_total)
        s0_sq = p_global * (1.0 - p_global)
        sp_counts = np.bincount(cell_id[sp_mask], minlength=n_cells).astype(np.float64)
        p_local = sp_counts[occupied] / n_occ
        s_sq = float(np.sum(cell_weights * (p_local - p_global) ** 2))
        sr_sq = sr_factor * s0_sq
        m_sp = (s0_sq - s_sq) / max(s0_sq - sr_sq, 1e-9)
        species_indices.append(float(np.clip(m_sp, 0.0, 1.0)))

    if not species_indices:
        return 0.0
    return float(np.clip(np.mean(species_indices), 0.0, 1.0))


@dataclass
class MixerConfig:
    """Configuration parameters for a 2D concrete mixer DEM simulation."""

    drum_radius: float = 0.60
    rpm: float = 20.0
    tilt_deg: float = 25.0
    n_blades: int = 3
    blade_angle_deg: float = 20.0
    blade_length_ratio: float = 0.25
    blade_thickness_radius: float = 0.008
    slump_mm: float = 100.0
    duration_s: float = 10.0
    dt: float = 0.0004
    n_gravel: int = 64
    n_sand: int = 112
    n_paste: int = 144
    seed: int = 42
    grid_n: int = 6
    sample_interval_s: float = 0.1
    record_fps: float = 30.0

    @property
    def omega(self) -> float:
        """Drum angular speed [rad/s], counter-clockwise positive."""
        return self.rpm * (2.0 * np.pi / 60.0)

    @property
    def g_eff(self) -> float:
        """In-plane effective gravitational acceleration [m/s^2]."""
        return G_ACCEL * float(np.cos(np.radians(self.tilt_deg)))

    @property
    def g_axial(self) -> float:
        """Axial gravitational component pressing against rear bulkhead [m/s^2]."""
        return G_ACCEL * float(np.sin(np.radians(self.tilt_deg)))

    @property
    def froude_number(self) -> float:
        """Dimensionless Froude number Fr = (omega^2 * R) / g_eff."""
        return compute_froude_number(self.rpm, self.drum_radius, self.tilt_deg)

    @property
    def flow_regime(self) -> str:
        """Flow regime classification based on Froude number."""
        return classify_regime(self.froude_number)

    @property
    def cohesion_scale(self) -> float:
        """Slump-mapped cohesion/viscosity factor in [0.05, 1.0].

        Lower slump (stiffer concrete, ~25 mm) -> higher cohesion (1.0).
        Higher slump (wetter concrete, ~225 mm) -> lower cohesion (0.05).
        """
        return float(np.clip((225.0 - self.slump_mm) / 200.0, 0.05, 1.0))

    @property
    def total_particles(self) -> int:
        return self.n_gravel + self.n_sand + self.n_paste


@dataclass
class SimulationResult:
    """Output metrics, time-series data, and optional animation frames."""

    config: MixerConfig
    times: np.ndarray
    homogeneity: np.ndarray
    power_w: np.ndarray
    cumulative_energy_j: np.ndarray
    torque_nm: np.ndarray
    initial_homogeneity: float
    final_homogeneity: float
    max_homogeneity: float
    time_to_90_s: Optional[float]
    froude_number: float
    flow_regime: str
    total_energy_j: float
    avg_torque_nm: float
    particle_count_start: int
    particle_count_end: int
    max_speed: float
    max_radius_ratio: float
    species: np.ndarray
    radii: np.ndarray
    frames: Optional[Dict[str, object]] = field(default=None)

    def to_summary_dict(self) -> Dict[str, object]:
        """Return a flat JSON/CSV-friendly dictionary of key metrics."""
        return {
            "rpm": self.config.rpm,
            "tilt_deg": self.config.tilt_deg,
            "n_blades": self.config.n_blades,
            "blade_angle_deg": self.config.blade_angle_deg,
            "slump_mm": self.config.slump_mm,
            "duration_s": self.config.duration_s,
            "initial_homogeneity": self.initial_homogeneity,
            "final_homogeneity": self.final_homogeneity,
            "max_homogeneity": self.max_homogeneity,
            "time_to_90_s": np.nan if self.time_to_90_s is None else self.time_to_90_s,
            "froude_number": self.froude_number,
            "flow_regime": self.flow_regime,
            "total_energy_j": self.total_energy_j,
            "avg_torque_nm": self.avg_torque_nm,
        }


class ConcreteMixerSim:
    """2D soft-sphere DEM simulation of a rotating concrete mixer drum."""

    # Contact & rheological material constants
    K_N_PP = 4.0e4          # Particle-particle normal stiffness [N/m]
    K_N_WALL = 6.5e4        # Particle-wall normal stiffness [N/m]
    K_N_BLADE = 6.5e4       # Particle-blade normal stiffness [N/m]
    RESTITUTION = 0.25      # Coefficient of restitution
    MU_PP_DRY = 0.45        # Friction between gravel/sand particles
    MU_PP_PASTE = 0.25      # Friction when cement paste is involved
    MU_WALL = 0.55          # Drum wall Coulomb friction
    MU_BLADE = 0.55         # Lifting blade Coulomb friction
    MU_BACK = 0.08          # Rear-bulkhead axial-tilt friction coupling
    V_T_REG = 0.05          # Tangential velocity regularization scale [m/s]
    D_BRIDGE = 0.008        # Paste liquid-bridge interaction gap [m]
    COHESION_BASE = 12.0    # Base liquid-bridge attraction [N/m]
    VISC_BASE = 6.0         # Base paste viscous damping [N*s/m^2]
    NEIGHBOR_SKIN = 0.030   # Neighbor-list skin margin [m]

    def __init__(self, config: Optional[MixerConfig] = None) -> None:
        self.config = config if config is not None else MixerConfig()
        self.rng = np.random.default_rng(self.config.seed)

        # Precompute restitution damping coefficient beta
        ln_e = float(np.log(self.RESTITUTION))
        self._beta = -ln_e / float(np.sqrt(np.pi * np.pi + ln_e * ln_e))

        # Initialize particle properties
        self.species, self.radii, self.masses, self.inertia = self._build_particles()
        self.inv_masses = 1.0 / self.masses
        self.inv_inertia = 1.0 / self.inertia
        self.n_particles = len(self.species)
        self.r_max = float(np.max(self.radii))

        # Precompute blade base geometry angles for fast rotation in _compute_forces
        n_b = self.config.n_blades
        self._blade_phi0 = np.arange(n_b, dtype=np.float64) * (2.0 * np.pi / n_b) if n_b > 0 else np.zeros(0)
        alpha = float(np.radians(self.config.blade_angle_deg))
        self._blade_cos_a = float(np.cos(alpha))
        self._blade_sin_a = float(np.sin(alpha))
        self._blade_len = self.config.drum_radius * self.config.blade_length_ratio
        self._blade_contact_r = self.radii + self.config.blade_thickness_radius
        self._blade_contact_r_sq = self._blade_contact_r * self._blade_contact_r
        self._gamma_nw_all = 2.0 * self._beta * np.sqrt(self.K_N_WALL * self.masses)
        self._gamma_tw_all = np.minimum(0.5 * self._gamma_nw_all, 0.25 * self.masses / self.config.dt)
        self._gamma_nb_all = 2.0 * self._beta * np.sqrt(self.K_N_BLADE * self.masses)
        self._gamma_tb_all = np.minimum(0.5 * self._gamma_nb_all, 0.25 * self.masses / self.config.dt)
        self._mg_eff = self.masses * self.config.g_eff
        self._mu_back_mg_ax = self.MU_BACK * self.masses * self.config.g_axial
        self._cohesion_coeff = self.COHESION_BASE * self.config.cohesion_scale
        self._visc_coeff = self.VISC_BASE * self.config.cohesion_scale

        # Dynamic state arrays
        self.pos = self._initialize_positions()
        self.vel = np.zeros((self.n_particles, 2), dtype=np.float64)
        self.ang_vel = np.zeros(self.n_particles, dtype=np.float64)
        self.time = 0.0
        self.cumulative_energy = 0.0
        self.max_speed_seen = 0.0
        self.max_radius_ratio_seen = float(
            np.max(np.linalg.norm(self.pos, axis=1) / self.config.drum_radius)
        )

        # Neighbor list cache
        self._pair_i = np.zeros(0, dtype=np.int64)
        self._pair_j = np.zeros(0, dtype=np.int64)
        self._pair_is_paste = np.zeros(0, dtype=bool)
        self._pair_r_sum = np.zeros(0, dtype=np.float64)
        self._pair_m_eff = np.zeros(0, dtype=np.float64)
        self._pair_gamma_n = np.zeros(0, dtype=np.float64)
        self._pair_gamma_t = np.zeros(0, dtype=np.float64)
        self._pair_mu = np.zeros(0, dtype=np.float64)
        self._cum_disp = np.inf

    def stability_diagnostics(self) -> Dict[str, object]:
        """Compute soft-sphere contact timestep stability metrics for the lightest particle."""
        m_min = float(np.min(self.masses))
        m_eff_min = 0.5 * m_min
        dt = float(self.config.dt)
        t_collision_pp = float(np.pi * np.sqrt(m_eff_min / self.K_N_PP))
        t_collision_wall = float(np.pi * np.sqrt(m_min / max(self.K_N_WALL, self.K_N_BLADE)))
        steps_pp = t_collision_pp / max(dt, 1e-12)
        steps_wall = t_collision_wall / max(dt, 1e-12)
        steps_min = min(steps_pp, steps_wall)
        return {
            "m_min": m_min,
            "m_eff_min": m_eff_min,
            "t_collision_pp": t_collision_pp,
            "t_collision_wall": t_collision_wall,
            "steps_per_collision_min": float(steps_min),
            "is_stable": bool(steps_min >= 20.0),
        }

    def _build_particles(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Create species IDs, polydisperse radii, masses, and rotational inertia."""
        cfg = self.config
        scale = cfg.drum_radius / 0.60

        species = np.concatenate([
            np.full(cfg.n_gravel, SPECIES_GRAVEL, dtype=np.int64),
            np.full(cfg.n_sand, SPECIES_SAND, dtype=np.int64),
            np.full(cfg.n_paste, SPECIES_PASTE, dtype=np.int64),
        ])

        r_gravel = 0.0285 * scale * self.rng.uniform(0.93, 1.07, size=cfg.n_gravel)
        r_sand = 0.0180 * scale * self.rng.uniform(0.92, 1.08, size=cfg.n_sand)
        r_paste = 0.0126 * scale * self.rng.uniform(0.92, 1.08, size=cfg.n_paste)
        radii = np.concatenate([r_gravel, r_sand, r_paste])

        densities = np.concatenate([
            np.full(cfg.n_gravel, 2650.0, dtype=np.float64),
            np.full(cfg.n_sand, 2600.0, dtype=np.float64),
            np.full(cfg.n_paste, 2100.0, dtype=np.float64),
        ])

        # 2D disk mass per unit depth [kg/m] and moment of inertia [kg*m]
        masses = densities * np.pi * radii * radii
        inertia = 0.5 * masses * radii * radii
        return species, radii, masses, inertia

    def _point_to_segments_min_dist(
        self,
        pt: np.ndarray,
        anchors: np.ndarray,
        directions: np.ndarray,
        blade_len: float,
    ) -> float:
        """Minimum distance from a 2D point to all initial blade segments."""
        if len(anchors) == 0:
            return float("inf")
        rel = pt[None, :] - anchors
        s = np.clip(np.sum(rel * directions, axis=1) / blade_len, 0.0, 1.0)
        closest = anchors + (s * blade_len)[:, None] * directions
        dists = np.linalg.norm(pt[None, :] - closest, axis=1)
        return float(np.min(dists))

    def _initialize_positions(self) -> np.ndarray:
        """Place particles in three non-overlapping horizontal strata (bottom-up).

        Gravel starts on the bottom, sand in the middle, and cement paste on top,
        yielding a physically realistic initially segregated batch (low H(0)).
        """
        cfg = self.config
        R = cfg.drum_radius
        r_b = cfg.blade_thickness_radius
        blade_len = R * cfg.blade_length_ratio
        anchors, _, directions = compute_blade_segments(
            R, cfg.n_blades, cfg.blade_angle_deg, cfg.blade_length_ratio, theta=0.0
        )

        positions = np.zeros((len(self.species), 2), dtype=np.float64)
        placed_mask = np.zeros(len(self.species), dtype=bool)
        species_order = [SPECIES_GRAVEL, SPECIES_SAND, SPECIES_PASTE]
        y_cursor = -R + 0.015
        pad = 0.003

        def _is_clear(cand: np.ndarray, r_i: float) -> bool:
            if float(np.linalg.norm(cand)) > (R - r_i - 0.006):
                return False
            if self._point_to_segments_min_dist(cand, anchors, directions, blade_len) <= (r_i + r_b + 0.006):
                return False
            if np.any(placed_mask):
                diff = positions[placed_mask] - cand[None, :]
                min_sep = self.radii[placed_mask] + r_i + pad
                if np.any(np.sum(diff * diff, axis=1) < (min_sep * min_sep)):
                    return False
            return True

        for sp in species_order:
            idxs = np.where(self.species == sp)[0]
            self.rng.shuffle(idxs)
            r_sp_max = float(np.max(self.radii[idxs]))
            y = y_cursor + r_sp_max
            y_max_placed = y_cursor

            cursor = 0
            while cursor < len(idxs) and y <= R - r_sp_max - 0.01:
                idx = idxs[cursor]
                r_i = self.radii[idx]
                max_center_r = R - r_i - 0.008
                if abs(y) >= max_center_r:
                    y += 0.012
                    continue
                x_limit = float(np.sqrt(max(0.0, max_center_r * max_center_r - y * y)))
                x_try = -x_limit + r_i
                placed_in_row = 0

                while cursor < len(idxs):
                    idx = idxs[cursor]
                    r_i = self.radii[idx]
                    if x_try > x_limit - r_i:
                        break
                    cand = np.array(
                        [x_try + float(self.rng.uniform(-0.0005, 0.0005)), y + float(self.rng.uniform(-0.0005, 0.0005))],
                        dtype=np.float64,
                    )
                    if _is_clear(cand, r_i):
                        positions[idx] = cand
                        placed_mask[idx] = True
                        y_max_placed = max(y_max_placed, y + r_i)
                        cursor += 1
                        placed_in_row += 1
                        if cursor < len(idxs):
                            x_try += r_i + self.radii[idxs[cursor]] + pad
                    else:
                        x_try += max(0.008, r_i * 0.45)

                y += (2.0 * r_sp_max + pad) if placed_in_row > 0 else max(0.010, r_sp_max * 0.6)

            # Safety fallback: find guaranteed non-overlapping positions anywhere valid
            while cursor < len(idxs):
                idx = idxs[cursor]
                r_i = self.radii[idx]
                found = False
                for _ in range(2000):
                    rad = (R - r_i - 0.01) * float(np.sqrt(self.rng.uniform(0.0, 1.0)))
                    ang = float(self.rng.uniform(0.0, 2.0 * np.pi))
                    cand = np.array([rad * np.cos(ang), rad * np.sin(ang)], dtype=np.float64)
                    if _is_clear(cand, r_i):
                        positions[idx] = cand
                        placed_mask[idx] = True
                        y_max_placed = max(y_max_placed, cand[1] + r_i)
                        found = True
                        break
                if not found:
                    raise RuntimeError(f"Failed to place particle {idx} without overlap.")
                cursor += 1

            y_cursor = y_max_placed + pad

        return positions

    def _rebuild_neighbor_list(self) -> None:
        """Rebuild candidate particle pairs via cKDTree with a safety skin."""
        cutoff = 2.0 * self.r_max + self.D_BRIDGE + self.NEIGHBOR_SKIN
        tree = cKDTree(self.pos)
        pairs = tree.query_pairs(r=cutoff, output_type="ndarray")

        if len(pairs) == 0:
            self._pair_i = np.zeros(0, dtype=np.int64)
            self._pair_j = np.zeros(0, dtype=np.int64)
            self._pair_is_paste = np.zeros(0, dtype=bool)
            self._pair_r_sum = np.zeros(0, dtype=np.float64)
            self._pair_m_eff = np.zeros(0, dtype=np.float64)
            self._pair_gamma_n = np.zeros(0, dtype=np.float64)
            self._pair_gamma_t = np.zeros(0, dtype=np.float64)
            self._pair_mu = np.zeros(0, dtype=np.float64)
            self._cum_disp = 0.0
            return

        idx_i = pairs[:, 0].astype(np.int64, copy=False)
        idx_j = pairs[:, 1].astype(np.int64, copy=False)
        is_paste = (self.species[idx_i] == SPECIES_PASTE) | (self.species[idx_j] == SPECIES_PASTE)
        r_sum = self.radii[idx_i] + self.radii[idx_j]
        mi = self.masses[idx_i]
        mj = self.masses[idx_j]
        m_eff = (mi * mj) / (mi + mj)
        gamma_n = 2.0 * self._beta * np.sqrt(self.K_N_PP * m_eff)
        # Keep explicit tangential damping strictly inside stability bound
        gamma_t = np.minimum(0.5 * gamma_n, 0.25 * m_eff / self.config.dt)
        mu = np.where(is_paste, self.MU_PP_PASTE, self.MU_PP_DRY)

        self._pair_i = idx_i
        self._pair_j = idx_j
        self._pair_is_paste = is_paste
        self._pair_r_sum = r_sum
        self._pair_m_eff = m_eff
        self._pair_gamma_n = gamma_n
        self._pair_gamma_t = gamma_t
        self._pair_mu = mu
        self._cum_disp = 0.0

    def _compute_forces(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Compute force components, particle torque, and drum motor driving torque."""
        cfg = self.config
        n = self.n_particles
        omega = cfg.omega
        R = cfg.drum_radius
        px = self.pos[:, 0]
        py = self.pos[:, 1]
        vx = self.vel[:, 0]
        vy = self.vel[:, 1]
        ang_vel = self.ang_vel
        radii = self.radii

        fx = np.zeros(n, dtype=np.float64)
        fy = -self._mg_eff.copy()
        torque = np.zeros(n, dtype=np.float64)

        # 2. Axial rear-bulkhead coupling (scaled by sin(tilt_deg))
        if cfg.g_axial > 0.0:
            dvx = vx + omega * py
            dvy = vy - omega * px
            dv_mag = np.sqrt(dvx * dvx + dvy * dvy)
            coeff = -self._mu_back_mg_ax * np.tanh(dv_mag * 20.0) / np.maximum(dv_mag, 1e-12)
            fbx = coeff * dvx
            fby = coeff * dvy
            fx += fbx
            fy += fby
            # Motor torque balances particle reaction on drum: tau_motor = r x F_on_p
            motor_torque = float((px * fby - py * fbx).sum())
        else:
            motor_torque = 0.0

        # 3. Particle-particle interactions (vectorized via neighbor list)
        if self._cum_disp >= 0.4 * self.NEIGHBOR_SKIN or self._pair_i.size == 0:
            self._rebuild_neighbor_list()

        if self._pair_i.size > 0:
            ii = self._pair_i
            jj = self._pair_j
            dx = px[ii] - px[jj]
            dy = py[ii] - py[jj]
            dist_sq = dx * dx + dy * dy
            r_sum = self._pair_r_sum
            cutoff_pair = r_sum + self.D_BRIDGE

            active = dist_sq < (cutoff_pair * cutoff_pair)
            if active.any():
                ii = ii[active]
                jj = jj[active]
                dx = dx[active]
                dy = dy[active]
                dist = np.sqrt(np.maximum(dist_sq[active], 1e-16))
                inv_dist = 1.0 / dist
                nx = dx * inv_dist
                ny = dy * inv_dist
                tx = -ny
                ty = nx

                gap = dist - r_sum[active]
                rvx = vx[ii] - vx[jj]
                rvy = vy[ii] - vy[jj]
                v_n = rvx * nx + rvy * ny

                m_act = len(ii)
                fpx = np.zeros(m_act, dtype=np.float64)
                fpy = np.zeros(m_act, dtype=np.float64)
                tau_i = np.zeros(m_act, dtype=np.float64)
                tau_j = np.zeros(m_act, dtype=np.float64)

                # Repulsive soft-sphere contact (gap < 0)
                coll = gap < 0.0
                if coll.any():
                    ic = ii[coll]
                    jc = jj[coll]
                    delta = -gap[coll]
                    fn = self.K_N_PP * delta - self._pair_gamma_n[active][coll] * v_n[coll]
                    fn = np.maximum(0.0, fn)

                    ri = radii[ic]
                    rj = radii[jc]
                    txc = tx[coll]
                    tyc = ty[coll]
                    vt = rvx[coll] * txc + rvy[coll] * tyc - ri * ang_vel[ic] - rj * ang_vel[jc]
                    ft_limit = self._pair_mu[active][coll] * fn
                    ft_visc = self._pair_gamma_t[active][coll] * np.abs(vt)
                    ft = -np.tanh(vt / self.V_T_REG) * np.minimum(ft_limit, ft_visc)

                    fpx[coll] = fn * nx[coll] + ft * txc
                    fpy[coll] = fn * ny[coll] + ft * tyc
                    tau_i[coll] = -ri * ft
                    tau_j[coll] = -rj * ft

                # Paste liquid-bridge cohesion & viscosity
                if self._cohesion_coeff > 0.0:
                    coh_mask = self._pair_is_paste[active]
                    if coh_mask.any():
                        gap_pos = np.maximum(0.0, gap[coh_mask])
                        w = 1.0 - gap_pos * (1.0 / self.D_BRIDGE)
                        np.clip(w, 0.0, 1.0, out=w)
                        f_coh = self._cohesion_coeff * w
                        c_visc = self._visc_coeff * w
                        fpx[coh_mask] -= f_coh * nx[coh_mask] + c_visc * rvx[coh_mask]
                        fpy[coh_mask] -= f_coh * ny[coh_mask] + c_visc * rvy[coh_mask]

                fx += np.bincount(ii, weights=fpx, minlength=n) - np.bincount(jj, weights=fpx, minlength=n)
                fy += np.bincount(ii, weights=fpy, minlength=n) - np.bincount(jj, weights=fpy, minlength=n)
                torque += np.bincount(ii, weights=tau_i, minlength=n) + np.bincount(jj, weights=tau_j, minlength=n)

        # 4. Rotating drum wall contact
        r_pos = np.sqrt(px * px + py * py)
        wall_delta = r_pos + radii - R
        wall_hit = wall_delta > 0.0
        if wall_hit.any():
            idx = np.flatnonzero(wall_hit)
            inv_rp = 1.0 / np.maximum(r_pos[idx], 1e-12)
            nx = -px[idx] * inv_rp
            ny = -py[idx] * inv_rp
            tx = -ny
            ty = nx

            cx = -nx * R
            cy = -ny * R
            rvx = vx[idx] + omega * cy
            rvy = vy[idx] - omega * cx
            vn = rvx * nx + rvy * ny

            fn = np.maximum(0.0, self.K_N_WALL * wall_delta[idx] - self._gamma_nw_all[idx] * vn)
            r_i = radii[idx]
            vt = rvx * tx + rvy * ty - r_i * ang_vel[idx]
            ft = -np.tanh(vt / self.V_T_REG) * np.minimum(self.MU_WALL * fn, self._gamma_tw_all[idx] * np.abs(vt))

            fwx = fn * nx + ft * tx
            fwy = fn * ny + ft * ty
            fx[idx] += fwx
            fy[idx] += fwy
            torque[idx] -= r_i * ft
            motor_torque += float((cx * fwy - cy * fwx).sum())

        # 5. Rotating internal lifting blades (capsule segments)
        n_blades = cfg.n_blades
        if n_blades > 0:
            theta = omega * self.time
            blade_len = self._blade_len
            cos_a = self._blade_cos_a
            sin_a = self._blade_sin_a
            phi = self._blade_phi0 + theta
            cos_p = np.cos(phi)
            sin_p = np.sin(phi)
            contact_r = self._blade_contact_r
            contact_r_sq = self._blade_contact_r_sq

            for b in range(n_blades):
                cp = float(cos_p[b])
                sp = float(sin_p[b])
                ax = R * cp
                ay = R * sp
                dirx = -cos_a * cp - sin_a * sp
                diry = -cos_a * sp + sin_a * cp
                proj = (px - ax) * dirx + (py - ay) * diry
                s = np.clip(proj, 0.0, blade_len)
                cx = ax + s * dirx
                cy = ay + s * diry
                dx = px - cx
                dy = py - cy
                dist_sq = dx * dx + dy * dy
                hit = dist_sq < contact_r_sq
                if hit.any():
                    idx = np.flatnonzero(hit)
                    dsq = dist_sq[idx]
                    dist = np.sqrt(np.maximum(dsq, 1e-16))
                    good = dist > 1e-8
                    inv_d = 1.0 / dist
                    nx = np.where(good, dx[idx] * inv_d, -diry)
                    ny = np.where(good, dy[idx] * inv_d, dirx)
                    tx = -ny
                    ty = nx

                    delta = contact_r[idx] - dist
                    cxh = cx[idx]
                    cyh = cy[idx]
                    rvx = vx[idx] + omega * cyh
                    rvy = vy[idx] - omega * cxh
                    vn = rvx * nx + rvy * ny

                    fn = np.maximum(0.0, self.K_N_BLADE * delta - self._gamma_nb_all[idx] * vn)
                    r_i = radii[idx]
                    vt = rvx * tx + rvy * ty - r_i * ang_vel[idx]
                    ft = -np.tanh(vt / self.V_T_REG) * np.minimum(self.MU_BLADE * fn, self._gamma_tb_all[idx] * np.abs(vt))

                    fbx = fn * nx + ft * tx
                    fby = fn * ny + ft * ty
                    fx[idx] += fbx
                    fy[idx] += fby
                    torque[idx] -= r_i * ft
                    motor_torque += float((cxh * fby - cyh * fbx).sum())

        return fx, fy, torque, motor_torque

    def step(self) -> float:
        """Advance simulation by one fixed timestep dt using symplectic Euler."""
        dt = self.config.dt
        fx, fy, torque, motor_torque = self._compute_forces()

        # Symplectic Euler update (in-place to avoid temporary allocations)
        inv_m_dt = self.inv_masses * dt
        self.vel[:, 0] += fx * inv_m_dt
        self.vel[:, 1] += fy * inv_m_dt
        self.ang_vel += torque * (self.inv_inertia * dt)

        # Hard numerical safety clamp on extreme speed outliers
        vx = self.vel[:, 0]
        vy = self.vel[:, 1]
        max_spd_sq = float((vx * vx + vy * vy).max())
        max_spd = max_spd_sq ** 0.5
        if max_spd > 15.0:
            self.vel *= 15.0 / max_spd
            max_spd = 15.0
        if max_spd > self.max_speed_seen:
            self.max_speed_seen = max_spd

        self.pos += self.vel * dt
        self.time += dt
        self._cum_disp += max_spd * dt

        # Track maximum radius ratio for containment verification
        px = self.pos[:, 0]
        py = self.pos[:, 1]
        r_ratio = float((px * px + py * py).max()) ** 0.5 / self.config.drum_radius
        if r_ratio > self.max_radius_ratio_seen:
            self.max_radius_ratio_seen = r_ratio

        # Mechanical energy input by motor (work = max(0, tau_motor * omega) * dt)
        power = max(0.0, motor_torque * self.config.omega)
        self.cumulative_energy += power * dt
        return motor_torque

    def run(self, record_frames: bool = False) -> SimulationResult:
        """Run the full simulation and return metrics, time series, and frames."""
        cfg = self.config
        n_steps = max(1, int(round(cfg.duration_s / cfg.dt)))
        sample_every = max(1, int(round(cfg.sample_interval_s / cfg.dt)))
        frame_every = max(1, int(round((1.0 / max(cfg.record_fps, 1.0)) / cfg.dt)))

        p_start = len(self.species)
        h_init = compute_homogeneity_index(self.pos, self.species, cfg.drum_radius, cfg.grid_n)

        times_list: List[float] = [0.0]
        h_list: List[float] = [h_init]
        torque_list: List[float] = [0.0]
        power_list: List[float] = [0.0]
        energy_list: List[float] = [0.0]

        frame_times: List[float] = []
        frame_positions: List[np.ndarray] = []
        frame_thetas: List[float] = []
        frame_h: List[float] = []

        if record_frames:
            frame_times.append(0.0)
            frame_positions.append(self.pos.astype(np.float32).copy())
            frame_thetas.append(0.0)
            frame_h.append(h_init)

        torque_accum = 0.0
        torque_count = 0
        time_to_90: Optional[float] = 0.0 if h_init >= 0.90 else None

        for step_idx in range(1, n_steps + 1):
            tau = self.step()
            torque_accum += tau
            torque_count += 1

            is_sample = (step_idx % sample_every == 0) or (step_idx == n_steps)
            is_frame = record_frames and ((step_idx % frame_every == 0) or (step_idx == n_steps))

            if is_sample or is_frame:
                h_val = compute_homogeneity_index(self.pos, self.species, cfg.drum_radius, cfg.grid_n)

            if is_sample:
                avg_tau = torque_accum / max(1, torque_count)
                avg_pow = max(0.0, avg_tau * cfg.omega)
                times_list.append(self.time)
                h_list.append(h_val)
                torque_list.append(avg_tau)
                power_list.append(avg_pow)
                energy_list.append(self.cumulative_energy)
                if time_to_90 is None and h_val >= 0.90:
                    time_to_90 = float(self.time)
                torque_accum = 0.0
                torque_count = 0

            if is_frame:
                frame_times.append(self.time)
                frame_positions.append(self.pos.astype(np.float32).copy())
                frame_thetas.append(cfg.omega * self.time)
                frame_h.append(h_val)

        times_arr = np.asarray(times_list, dtype=np.float64)
        h_arr = np.asarray(h_list, dtype=np.float64)
        torque_arr = np.asarray(torque_list, dtype=np.float64)
        power_arr = np.asarray(power_list, dtype=np.float64)
        energy_arr = np.asarray(energy_list, dtype=np.float64)

        # Average final homogeneity over the last 0.5 s window to suppress single-frame noise
        final_window_start = max(0.0, cfg.duration_s - 0.5)
        final_mask = times_arr >= final_window_start
        final_h = float(np.mean(h_arr[final_mask])) if np.any(final_mask) else float(h_arr[-1])
        avg_torque = float(np.mean(np.abs(torque_arr[1:]))) if len(torque_arr) > 1 else 0.0

        frames_payload: Optional[Dict[str, object]] = None
        if record_frames:
            frames_payload = {
                "times": np.asarray(frame_times, dtype=np.float64),
                "positions": np.stack(frame_positions, axis=0),
                "thetas": np.asarray(frame_thetas, dtype=np.float64),
                "homogeneity": np.asarray(frame_h, dtype=np.float64),
                "species": self.species.copy(),
                "radii": self.radii.copy(),
            }

        return SimulationResult(
            config=cfg,
            times=times_arr,
            homogeneity=h_arr,
            power_w=power_arr,
            cumulative_energy_j=energy_arr,
            torque_nm=torque_arr,
            initial_homogeneity=float(h_init),
            final_homogeneity=final_h,
            max_homogeneity=float(np.max(h_arr)),
            time_to_90_s=time_to_90,
            froude_number=cfg.froude_number,
            flow_regime=cfg.flow_regime,
            total_energy_j=float(self.cumulative_energy),
            avg_torque_nm=avg_torque,
            particle_count_start=p_start,
            particle_count_end=len(self.species),
            max_speed=float(self.max_speed_seen),
            max_radius_ratio=float(self.max_radius_ratio_seen),
            species=self.species.copy(),
            radii=self.radii.copy(),
            frames=frames_payload,
        )


def run_simulation(config: MixerConfig, record_frames: bool = False) -> SimulationResult:
    """Convenience helper to create and run a ConcreteMixerSim."""
    return ConcreteMixerSim(config).run(record_frames=record_frames)


if __name__ == "__main__":
    import time as _time

    t0 = _time.perf_counter()
    res = run_simulation(MixerConfig(rpm=20.0, tilt_deg=25.0, n_blades=3, blade_angle_deg=20.0))
    elapsed = _time.perf_counter() - t0
    print(
        f"Demo run ({res.config.total_particles} particles, {res.config.duration_s:.1f}s) "
        f"finished in {elapsed:.2f}s"
    )
    print(
        f"  H(0)={res.initial_homogeneity:.3f} -> H_final={res.final_homogeneity:.3f} "
        f"(max={res.max_homogeneity:.3f}, t90={res.time_to_90_s})"
    )
    print(
        f"  Fr={res.froude_number:.3f} ({res.flow_regime}), "
        f"E={res.total_energy_j:.1f} J, tau_avg={res.avg_torque_nm:.1f} N*m, "
        f"max_v={res.max_speed:.2f} m/s, max_r/R={res.max_radius_ratio:.4f}"
    )
