import argparse
import csv
from pathlib import Path

from analysis.plot_flight import plot_flight_dashboard
from analysis.plot_intercept import plot_intercept_dashboard
from core.ccsds_stream import stream_records_udp
from sim.intercept import InterceptConfig, run_intercept_engagement
from sim.vehicle import get_vehicle_preset, run_trajectory


def main():
    parser = argparse.ArgumentParser(description="3-DOF Rocket, Ballistic & ProNav Interceptor Simulator")
    parser.add_argument("--vehicle", choices=["orbital", "ballistic", "intercept"], default="orbital")
    parser.add_argument("--dt", type=float, default=0.2, help="RK4 integration step in seconds (orbital/ballistic)")
    parser.add_argument("--max-time", type=float, default=650.0, help="Max simulation time in seconds")
    parser.add_argument("--lat", type=float, default=None, help="Launch / battery latitude (deg)")
    parser.add_argument("--lon", type=float, default=None, help="Launch / battery longitude (deg)")
    parser.add_argument("--azimuth", type=float, default=None, help="Launch azimuth clockwise from North (deg)")
    parser.add_argument("--nav-gain", type=float, default=4.0, help="ProNav navigation constant N (intercept mode)")
    parser.add_argument("--max-lat-g", type=float, default=25.0, help="Interceptor max lateral accel in g")
    parser.add_argument("--evasive-g", type=float, default=0.0, help="Target sinusoidal evasive weave in g")
    parser.add_argument("--no-j2", action="store_true", help="Disable WGS-84 J2 oblateness perturbation")
    parser.add_argument("--no-rotation", action="store_true", help="Disable rotating Earth / Coriolis frame")
    parser.add_argument("--no-wind", action="store_true", help="Disable jet-stream wind shear layers")
    parser.add_argument("--stream-udp", type=str, default=None,
                        help="Stream live CCSDS binary frames to host:port (e.g., 127.0.0.1:5005)")
    parser.add_argument("--stream-hz", type=float, default=25.0, help="UDP stream frame rate (Hz)")
    parser.add_argument("--stream-stride", type=int, default=10, help="Send every Nth record over UDP")
    args = parser.parse_args()

    if args.vehicle == "intercept":
        cfg = InterceptConfig(
            battery_lat_deg=32.7459 if args.lat is None else args.lat,
            battery_lon_deg=-96.9978 if args.lon is None else args.lon,
            nav_gain=args.nav_gain,
            max_lat_g=args.max_lat_g,
            evasive_g=args.evasive_g,
        )
        records, summary = run_intercept_engagement(
            cfg,
            max_time_s=min(args.max_time, 180.0),
            include_j2=not args.no_j2,
            rotating_earth=not args.no_rotation,
            include_wind=not args.no_wind,
        )

        csv_path = Path("output") / "intercept_telemetry.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="ascii") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        plot_path = Path("docs") / "intercept_dashboard.png"
        plot_intercept_dashboard(records, summary, plot_path)

        print("=== ProNav Intercept Engagement Summary ===")
        print(f"  Outcome          : {summary['outcome']}")
        print(f"  Miss Distance    : {summary['miss_distance_m']:.3f} m")
        print(f"  Intercept Time   : T+{summary['intercept_time_s']:.2f} s")
        print(f"  Intercept Point  : alt {summary['intercept_alt_km']:.2f} km, downrange {summary['intercept_downrange_km']:.2f} km")
        print(f"  Closing Velocity : {summary['closing_vel_m_s']:.1f} m/s")
        print(f"  Guidance Params  : N={summary['nav_gain']:.1f}, MaxLat={summary['max_lat_g']:.1f} g, TargetWeave={summary['evasive_g']:.1f} g")
        print(f"  Peak Lat / Total : {summary['peak_cmd_g']:.2f} g / {summary['peak_total_g']:.2f} g (Peak Mach {summary['peak_mach']:.2f})")
        print(f"  CSV Export       : {csv_path}")
        print(f"  Dashboard PNG    : {plot_path}")

        if args.stream_udp:
            host, port_str = args.stream_udp.rsplit(":", 1)
            sent = stream_records_udp(
                records, host, int(port_str),
                hz=args.stream_hz, stride=args.stream_stride, apid=0x302
            )
            print(f"  CCSDS UDP Link   : Streamed {sent} binary frames -> {host}:{port_str} (APID 0x302)")
        return

    cfg = get_vehicle_preset(args.vehicle)
    lat = cfg.default_lat_deg if args.lat is None else args.lat
    lon = cfg.default_lon_deg if args.lon is None else args.lon
    az = cfg.default_azimuth_deg if args.azimuth is None else args.azimuth

    records, events = run_trajectory(
        cfg,
        dt=args.dt,
        max_time_s=args.max_time,
        launch_lat_deg=lat,
        launch_lon_deg=lon,
        launch_azimuth_deg=az,
        include_j2=not args.no_j2,
        rotating_earth=not args.no_rotation,
        include_wind=not args.no_wind,
    )

    max_alt = max(records, key=lambda r: r["altitude_m"])
    max_vel = max(records, key=lambda r: r["speed_m_s"])
    max_q = max(records, key=lambda r: r["q_pa"])
    max_g = max(records, key=lambda r: r["g_load"])
    max_heat = max(records, key=lambda r: r["heat_flux_kw_m2"])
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
    print(f"  Launch Site   : lat={lat:.4f}, lon={lon:.4f}, azimuth={az:.1f} deg")
    print(f"  Physics Flags : J2={not args.no_j2}, RotatingEarth={not args.no_rotation}, WindShear={not args.no_wind}")
    print(f"  Liftoff Mass  : {cfg.liftoff_mass_kg:,.0f} kg")
    print(f"  Flight Time   : {final['time_s']:.1f} s ({len(records)} RK4 steps @ dt={args.dt}s)")
    print(f"  Peak Altitude : {max_alt['altitude_m'] / 1000.0:.2f} km (T+{max_alt['time_s']:.1f} s)")
    print(f"  Max Velocity  : {max_vel['speed_m_s']:.1f} m/s (Max Air Mach {max(r['mach'] for r in records):.2f})")
    print(f"  Max-Q         : {max_q['q_pa'] / 1000.0:.2f} kPa @ alt {max_q['altitude_m'] / 1000.0:.2f} km (T+{max_q['time_s']:.1f} s)")
    print(f"  Peak Heating  : {max_heat['heat_flux_kw_m2']:.1f} kW/m^2 (T+{max_heat['time_s']:.1f} s)")
    print(f"  Peak G-Load   : {max_g['g_load']:.2f} g (T+{max_g['time_s']:.1f} s)")
    print(f"  ECEF Downrange: {final['downrange_m'] / 1000.0:.2f} km -> end ({final['lat_deg']:.2f}, {final['lon_deg']:.2f})")
    for ev_t, ev_name, ev_dr, ev_alt in events:
        print(f"  Event         : T+{ev_t:.1f}s -> {ev_name} (alt {ev_alt:.1f} km, downrange {ev_dr:.1f} km)")
    print(f"  CSV Export    : {csv_path}")
    print(f"  Dashboard PNG : {plot_path}")

    if args.stream_udp:
        host, port_str = args.stream_udp.rsplit(":", 1)
        sent = stream_records_udp(records, host, int(port_str), hz=args.stream_hz, stride=args.stream_stride)
        print(f"  CCSDS UDP Link: Streamed {sent} binary frames -> {host}:{port_str} (APID 0x301)")


if __name__ == "__main__":
    main()
