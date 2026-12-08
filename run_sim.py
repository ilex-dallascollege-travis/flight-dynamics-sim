import argparse
import csv
from pathlib import Path

from analysis.plot_flight import plot_flight_dashboard
from sim.vehicle import get_vehicle_preset, run_trajectory


def main():
    parser = argparse.ArgumentParser(description="3-DOF Rocket & Ballistic Trajectory Simulator")
    parser.add_argument("--vehicle", choices=["orbital", "ballistic"], default="orbital")
    parser.add_argument("--dt", type=float, default=0.2, help="RK4 integration step in seconds")
    parser.add_argument("--max-time", type=float, default=650.0, help="Max simulation time in seconds")
    args = parser.parse_args()

    cfg = get_vehicle_preset(args.vehicle)
    records, events = run_trajectory(cfg, dt=args.dt, max_time_s=args.max_time)

    max_alt = max(records, key=lambda r: r["altitude_m"])
    max_vel = max(records, key=lambda r: r["speed_m_s"])
    max_q = max(records, key=lambda r: r["q_pa"])
    max_g = max(records, key=lambda r: r["g_load"])
    final = records[-1]

    csv_path = Path("output") / f"{args.vehicle}_telemetry.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    plot_path = Path("docs") / f"{args.vehicle}_dashboard.png"
    plot_flight_dashboard(records, events, args.vehicle, plot_path)

    print(f"=== Flight Summary ({args.vehicle.upper()}) ===")
    print(f"  Liftoff Mass  : {cfg.liftoff_mass_kg:,.0f} kg")
    print(f"  Flight Time   : {final['time_s']:.1f} s ({len(records)} RK4 steps @ dt={args.dt}s)")
    print(f"  Peak Altitude : {max_alt['altitude_m'] / 1000.0:.2f} km (T+{max_alt['time_s']:.1f} s)")
    print(f"  Max Velocity  : {max_vel['speed_m_s']:.1f} m/s (Mach {max_vel['mach']:.2f})")
    print(f"  Max-Q         : {max_q['q_pa'] / 1000.0:.2f} kPa @ alt {max_q['altitude_m'] / 1000.0:.2f} km (T+{max_q['time_s']:.1f} s)")
    print(f"  Peak G-Load   : {max_g['g_load']:.2f} g (T+{max_g['time_s']:.1f} s)")
    print(f"  Downrange     : {final['downrange_m'] / 1000.0:.2f} km")
    for ev_t, ev_name, ev_dr, ev_alt in events:
        print(f"  Event         : T+{ev_t:.1f}s -> {ev_name} (alt {ev_alt:.1f} km, downrange {ev_dr:.1f} km)")
    print(f"  CSV Export    : {csv_path}")
    print(f"  Dashboard PNG : {plot_path}")


if __name__ == "__main__":
    main()
