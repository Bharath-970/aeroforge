"""
Visualization module.

Produces:
  1. Landing trajectory plot (altitude, velocity, throttle vs time)
  2. 3D orbit plot (asset trajectory + threat objects + conjunction markers)
  3. Conjunction risk timeline
  4. Real-time animation (optional, for demo)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import Axes3D
from typing import Optional


# ------------------------------------------------------------------ #
#  Landing plots                                                      #
# ------------------------------------------------------------------ #

def plot_landing(telemetry: list, save_path: str = None) -> None:
    """
    4-panel landing telemetry plot.
    """
    if not telemetry:
        print("[VIZ] No telemetry data")
        return

    t    = [r.time         for r in telemetry]
    alt  = [r.altitude     for r in telemetry]
    vz   = [r.velocity_z   for r in telemetry]
    thr  = [r.throttle     for r in telemetry]
    fuel = [r.fuel_mass    for r in telemetry]
    gp   = [np.degrees(r.gimbal_pitch) for r in telemetry]

    # Color-code by flight phase
    phases = [r.phase for r in telemetry]
    phase_colors = {
        "POWERED_DESCENT":   "dodgerblue",
        "TERMINAL_APPROACH": "orange",
        "TOUCHDOWN":         "green",
        "ABORT":             "red",
    }

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Autonomous Rocket Landing — Telemetry", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # Altitude
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, alt, color="dodgerblue", lw=2)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Altitude (m)")
    ax1.set_title("Altitude")
    ax1.grid(True, alpha=0.3)
    _add_phase_bands(ax1, t, phases, phase_colors)

    # Vertical velocity
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t, vz, color="firebrick", lw=2)
    ax2.axhline(y=0, color="k", ls="--", lw=0.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Vertical velocity (m/s)")
    ax2.set_title("Vertical Velocity")
    ax2.grid(True, alpha=0.3)

    # Throttle
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.fill_between(t, thr, alpha=0.6, color="darkorange")
    ax3.plot(t, thr, color="darkorange", lw=1.5)
    ax3.set_ylim(0, 1.05)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Throttle (0–1)")
    ax3.set_title("Throttle Command")
    ax3.grid(True, alpha=0.3)

    # Fuel
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t, fuel, color="green", lw=2)
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("Fuel mass (kg)")
    ax4.set_title("Fuel Remaining")
    ax4.grid(True, alpha=0.3)

    # Gimbal pitch
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(t, gp, color="purple", lw=2)
    ax5.axhline(y=0, color="k", ls="--", lw=0.8)
    ax5.set_xlabel("Time (s)")
    ax5.set_ylabel("Gimbal pitch (deg)")
    ax5.set_title("TVC Gimbal Pitch")
    ax5.grid(True, alpha=0.3)

    # Altitude vs velocity (phase-plane)
    ax6 = fig.add_subplot(gs[1, 2])
    sc = ax6.scatter(vz, alt, c=t, cmap="viridis", s=4)
    ax6.set_xlabel("Vertical velocity (m/s)")
    ax6.set_ylabel("Altitude (m)")
    ax6.set_title("Phase Plane (Alt vs Vz)")
    plt.colorbar(sc, ax=ax6, label="Time (s)")
    ax6.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Landing plot saved: {save_path}")
    else:
        plt.tight_layout()
        plt.show()


# ------------------------------------------------------------------ #
#  Orbit plots                                                        #
# ------------------------------------------------------------------ #

def plot_orbit(asset_positions: np.ndarray,
               threat_positions: dict[str, np.ndarray] = None,
               conjunction_positions: list = None,
               save_path: str = None) -> None:
    """
    3D orbit visualization in ECI frame.

    asset_positions: (N, 3) ECI positions (m)
    threat_positions: {name: (N, 3)} for threat objects
    conjunction_positions: list of (pos_asset, pos_threat) at TCA
    """
    from config.constants import EARTH_RADIUS_M

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("Orbital Operations — ECI Frame", fontsize=13, fontweight="bold")

    # Earth sphere
    u = np.linspace(0, 2*np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    R = EARTH_RADIUS_M / 1000  # km for display
    xs = R * np.outer(np.cos(u), np.sin(v))
    ys = R * np.outer(np.sin(u), np.sin(v))
    zs = R * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(xs, ys, zs, color="deepskyblue", alpha=0.3, linewidth=0)

    # Asset orbit
    if asset_positions is not None and len(asset_positions):
        p = asset_positions / 1000  # m → km
        ax.plot(p[:,0], p[:,1], p[:,2], "lime", lw=2, label="Asset orbit", zorder=5)
        ax.scatter(*p[0], color="lime", s=50, zorder=6)  # start marker

    # Threat orbits
    if threat_positions:
        for name, pos in list(threat_positions.items())[:20]:   # max 20 threats
            p = pos / 1000
            ax.plot(p[:,0], p[:,1], p[:,2], "gray", lw=0.5, alpha=0.4)

    # Conjunction markers
    if conjunction_positions:
        for ap, tp in conjunction_positions[:10]:
            ap_km = ap / 1000
            tp_km = tp / 1000
            ax.scatter(*ap_km, color="red", s=80, zorder=7, marker="X")
            ax.scatter(*tp_km, color="orange", s=40, zorder=7, marker="o")
            ax.plot([ap_km[0], tp_km[0]],
                    [ap_km[1], tp_km[1]],
                    [ap_km[2], tp_km[2]],
                    "r--", lw=1, alpha=0.7)

    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_zlabel("Z (km)")
    ax.legend(loc="upper left", fontsize=9)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Orbit plot saved: {save_path}")
    else:
        plt.tight_layout()
        plt.show()


def plot_conjunction_risk(conjunctions: list, save_path: str = None) -> None:
    """
    Conjunction risk timeline — miss distance and Pc for all events.
    """
    if not conjunctions:
        print("[VIZ] No conjunction data")
        return

    names  = [c.threat_name[:12] for c in conjunctions]
    dists  = [c.miss_distance_m / 1000 for c in conjunctions]   # km
    probs  = [c.collision_probability for c in conjunctions]
    levels = [c.risk_level for c in conjunctions]
    colors = {"RED": "red", "YELLOW": "orange", "GREEN": "green"}
    bar_colors = [colors[lvl] for lvl in levels]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle("Conjunction Assessment", fontsize=14, fontweight="bold")

    # Miss distances
    y_pos = range(len(names))
    bars = ax1.barh(y_pos, dists, color=bar_colors, alpha=0.8, edgecolor="k", lw=0.5)
    ax1.axvline(x=1.0, color="red", ls="--", lw=1.5, label="1 km warning threshold")
    ax1.set_yticks(list(y_pos))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlabel("Miss Distance (km)")
    ax1.set_title("Miss Distance at TCA")
    ax1.legend()
    ax1.grid(True, axis="x", alpha=0.3)

    # Collision probability
    ax2.bar(y_pos, probs, color=bar_colors, alpha=0.8, edgecolor="k", lw=0.5)
    ax2.axhline(y=1e-4, color="red", ls="--", lw=1.5, label="Red threshold (1e-4)")
    ax2.axhline(y=1e-5, color="orange", ls="--", lw=1.0, label="Yellow threshold (1e-5)")
    ax2.set_yscale("log")
    ax2.set_xticks(list(y_pos))
    ax2.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Collision Probability (Pc)")
    ax2.set_title("Collision Probability")
    ax2.legend()
    ax2.grid(True, axis="y", alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[VIZ] Conjunction plot saved: {save_path}")
    else:
        plt.tight_layout()
        plt.show()


# ------------------------------------------------------------------ #
#  Helpers                                                            #
# ------------------------------------------------------------------ #

def _add_phase_bands(ax, t, phases, colors):
    """Add colored background bands for flight phases."""
    if not phases:
        return
    start = t[0]
    prev_phase = phases[0]
    for i in range(1, len(phases)):
        if phases[i] != prev_phase or i == len(phases) - 1:
            color = colors.get(prev_phase, "lightgray")
            ax.axvspan(start, t[i], alpha=0.1, color=color, label=prev_phase)
            start = t[i]
            prev_phase = phases[i]
