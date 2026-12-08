from pathlib import Path

import matplotlib.pyplot as plt


def plot_intercept_dashboard(records, summary: dict, out_path: Path):
    times = [r["time_s"] for r in records]
    m_dr = [r["downrange_m"] / 1000.0 for r in records]
    m_alt = [r["altitude_m"] / 1000.0 for r in records]
    t_dr = [r["target_downrange_m"] / 1000.0 for r in records]
    t_alt = [r["target_alt_m"] / 1000.0 for r in records]
    rng_km = [r["range_m"] / 1000.0 for r in records]
    vc_km_s = [r["closing_vel_m_s"] / 1000.0 for r in records]
    cmd_g = [r["cmd_g"] for r in records]
    los_deg_s = [r["los_rate_deg_s"] for r in records]
    m_mach = [r["mach"] for r in records]
    t_mach = [r["target_mach"] for r in records]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#0d1117")
    status = f"{summary['outcome']} | Miss = {summary['miss_distance_m']:.2f} m | N = {summary['nav_gain']:.1f}"
    fig.suptitle(
        f"flight-dynamics-sim | 3D ProNav Interceptor Engagement ({status})",
        color="#f0f6fc", fontsize=13.5, fontweight="bold",
    )

    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        ax.grid(color="#30363d", linestyle="--", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # 1. Engagement Geometry
    ax0 = axes[0, 0]
    ax0.plot(t_dr, t_alt, color="#f85149", linewidth=2.2, label="Incoming Target")
    ax0.plot(m_dr, m_alt, color="#58a6ff", linewidth=2.2, label="ProNav Interceptor")
    ax0.scatter([m_dr[0]], [m_alt[0]], color="#3fb950", s=55, zorder=5, label="Defense Battery")
    ax0.scatter([m_dr[-1]], [m_alt[-1]], color="#d29922", marker="*", s=180, zorder=6,
                label=f"CPA ({summary['miss_distance_m']:.2f} m)")
    ax0.set_title("Engagement Geometry (ECEF Altitude vs Downrange)", color="#f0f6fc")
    ax0.set_xlabel("Downrange East of Battery (km)", color="#c9d1d9")
    ax0.set_ylabel("Altitude (km)", color="#c9d1d9")
    ax0.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    # 2. Slant Range & Closing Velocity
    ax1 = axes[0, 1]
    ax1.plot(times, rng_km, color="#58a6ff", linewidth=2.0, label="Slant Range (km)")
    ax1.set_title("Slant Range & Closing Velocity", color="#f0f6fc")
    ax1.set_xlabel("Time (s)", color="#c9d1d9")
    ax1.set_ylabel("Range (km)", color="#58a6ff")
    ax1_r = ax1.twinx()
    ax1_r.plot(times, vc_km_s, color="#3fb950", linewidth=1.8, linestyle="--", label="Closing Vel (km/s)")
    ax1_r.set_ylabel("Closing Velocity (km/s)", color="#3fb950")
    ax1_r.tick_params(colors="#3fb950")
    for spine in ax1_r.spines.values():
        spine.set_color("#30363d")

    # 3. ProNav Commanded Lateral G & LOS Rate
    ax2 = axes[1, 0]
    ax2.plot(times, cmd_g, color="#d29922", linewidth=2.0, label="ProNav Lat G")
    ax2.set_title(f"Guidance Effort (Peak Lat Cmd = {summary['peak_cmd_g']:.2f} g)", color="#f0f6fc")
    ax2.set_xlabel("Time (s)", color="#c9d1d9")
    ax2.set_ylabel("Commanded Lateral Accel (g)", color="#d29922")
    ax2_r = ax2.twinx()
    ax2_r.plot(times, los_deg_s, color="#a371f7", linewidth=1.4, linestyle=":", label="LOS Rate (deg/s)")
    ax2_r.set_ylabel("LOS Rate (deg/s)", color="#a371f7")
    ax2_r.tick_params(colors="#a371f7")
    for spine in ax2_r.spines.values():
        spine.set_color("#30363d")

    # 4. Mach Profiles
    ax3 = axes[1, 1]
    ax3.plot(times, m_mach, color="#58a6ff", linewidth=2.0, label="Interceptor Mach")
    ax3.plot(times, t_mach, color="#f85149", linewidth=1.8, linestyle="--", label="Target Mach")
    ax3.set_title(f"Mach Profiles (Interceptor Peak = Mach {summary['peak_mach']:.2f})", color="#f0f6fc")
    ax3.set_xlabel("Time (s)", color="#c9d1d9")
    ax3.set_ylabel("Mach Number", color="#c9d1d9")
    ax3.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#f0f6fc", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
