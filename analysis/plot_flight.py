from pathlib import Path

import matplotlib.pyplot as plt


def plot_flight_dashboard(records, events, vehicle_name: str, out_path: Path):
    times = [r["time_s"] for r in records]
    alt_km = [r["altitude_m"] / 1000.0 for r in records]
    dr_km = [r["downrange_m"] / 1000.0 for r in records]
    vel_km_s = [r["speed_m_s"] / 1000.0 for r in records]
    mach = [r["mach"] for r in records]
    q_kpa = [r["q_pa"] / 1000.0 for r in records]
    g_load = [r["g_load"] for r in records]

    max_q_idx = max(range(len(q_kpa)), key=lambda i: q_kpa[i])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#0d1117")
    fig.suptitle(f"flight-dynamics-sim | {vehicle_name.upper()} 3-DOF Trajectory Dashboard",
                 color="#f0f6fc", fontsize=14, fontweight="bold")

    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # 1. Altitude vs Downrange
    ax0 = axes[0, 0]
    ax0.plot(dr_km, alt_km, color="#58a6ff", linewidth=2.2)
    ax0.scatter([dr_km[max_q_idx]], [alt_km[max_q_idx]], color="#f85149", zorder=5,
                label=f"Max-Q ({q_kpa[max_q_idx]:.1f} kPa)")
    for _, label, ev_dr, ev_alt in events:
        ax0.scatter([ev_dr], [ev_alt], color="#d29922", zorder=6, label=label)
    ax0.set_title("Trajectory Profile", color="#f0f6fc")
    ax0.set_xlabel("Downrange (km)", color="#c9d1d9")
    ax0.set_ylabel("Altitude (km)", color="#c9d1d9")
    ax0.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    # 2. Velocity & Mach vs Time
    ax1 = axes[0, 1]
    ax1.plot(times, vel_km_s, color="#3fb950", linewidth=2.0, label="Velocity (km/s)")
    ax1.set_title("Velocity & Mach Number", color="#f0f6fc")
    ax1.set_xlabel("Time (s)", color="#c9d1d9")
    ax1.set_ylabel("Velocity (km/s)", color="#3fb950")
    ax1_r = ax1.twinx()
    ax1_r.plot(times, mach, color="#a371f7", linewidth=1.6, linestyle="--", label="Mach")
    ax1_r.set_ylabel("Mach", color="#a371f7")
    ax1_r.tick_params(colors="#a371f7")
    for spine in ax1_r.spines.values():
        spine.set_color("#30363d")

    # 3. Dynamic Pressure (Max-Q)
    ax2 = axes[1, 0]
    ax2.plot(times, q_kpa, color="#f85149", linewidth=2.0)
    ax2.axvline(times[max_q_idx], color="#d29922", linestyle=":", linewidth=1.2)
    ax2.set_title(f"Dynamic Pressure (Max-Q = {q_kpa[max_q_idx]:.1f} kPa @ T+{times[max_q_idx]:.1f}s)",
                  color="#f0f6fc")
    ax2.set_xlabel("Time (s)", color="#c9d1d9")
    ax2.set_ylabel("Dynamic Pressure q (kPa)", color="#c9d1d9")

    # 4. Felt G-Load vs Time
    ax3 = axes[1, 1]
    ax3.plot(times, g_load, color="#d29922", linewidth=2.0)
    ax3.set_title(f"Axial / Felt G-Load (Peak = {max(g_load):.2f} g)", color="#f0f6fc")
    ax3.set_xlabel("Time (s)", color="#c9d1d9")
    ax3.set_ylabel("Acceleration (g)", color="#c9d1d9")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
