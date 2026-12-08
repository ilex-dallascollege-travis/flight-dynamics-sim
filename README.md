# flight-dynamics-sim

A modular 3-DOF aerospace trajectory and flight-dynamics simulator in Python modeling multi-stage orbital launches and high-speed ballistic flights from liftoff through orbit or impact, with live binary CCSDS telemetry streaming into [`sat-telemetry-link`](https://github.com/ilex-dallascollege-travis/sat-telemetry-link).

> **Scope:** Built strictly from open aerospace engineering standards and textbooks (US Standard Atmosphere 1976, WGS-84 geodesy, classical astrodynamics, and CCSDS 133.0-B-2).

![Orbital 3-DOF Trajectory Dashboard](docs/orbital_dashboard.png)

## Physics & Modeling Modules

| Module | Implemented Effects |
| :--- | :--- |
| **Integrator (`core/integrator.py`)** | Fixed-step 4th-order Runge-Kutta (RK4) 3D state propagation validated for 1-orbit energy conservation (`< 1e-6` relative drift) |
| **Gravity (`physics/gravity.py`)** | Inverse-square two-body gravity plus WGS-84 $J_2$ oblateness perturbation ($J_2 = 1.08262668 \times 10^{-3}$) |
| **Reference Frames (`core/frames.py`)** | ECI/ECEF coordinate transforms, launch-site latitude velocity boost ($\vec{\omega}_E \times \vec{r}$), rotating-frame ground track, and configurable launch azimuth |
| **Atmosphere (`physics/atmosphere.py`)** | 7-layer US Standard Atmosphere 1976 (density, pressure, temperature, speed of sound) with exponential mesopause-to-vacuum transition |
| **Aerodynamics (`physics/aerodynamics.py`)** | Mach-dependent drag polar $C_D(M)$ with transonic wave-drag rise, dynamic pressure ($q$ / Max-Q), altitude-layered jet-stream wind shear, and Sutton-Graves convective aero-heating |
| **Propulsion & Staging (`sim/vehicle.py`)** | Altitude-compensated nozzle thrust ($F_{\text{vac}}$ to $F_{\text{sl}}$), continuous mass depletion, multi-stage jettison, and separation coast delays |
| **Telemetry Link (`core/ccsds_stream.py`)** | Real-time 20-byte big-endian CCSDS binary packet encoder with CRC-16/CCITT-FALSE streaming over UDP (`APID 0x301`) |

## Ballistic Flight Profile

![Ballistic 3-DOF Trajectory Dashboard](docs/ballistic_dashboard.png)

## Repository Structure

```text
flight-dynamics-sim/
??? core/
?   ??? integrator.py        # 4th-order Runge-Kutta (RK4) solver
?   ??? frames.py            # ECI/ECEF transforms, local ENU, Earth rotation
?   ??? ccsds_stream.py      # Binary CCSDS + CRC-16 UDP telemetry transmitter
??? physics/
?   ??? gravity.py           # Inverse-square gravity & WGS-84 J2 perturbation
?   ??? atmosphere.py        # US Standard Atmosphere 1976 model
?   ??? aerodynamics.py      # Mach Cd(M), dynamic pressure, wind shear, Sutton-Graves heating
??? sim/
?   ??? vehicle.py           # Multi-stage vehicle presets & trajectory propagator
??? analysis/
?   ??? plot_flight.py       # 4-panel dark-mode flight dashboard generator
??? tests/
?   ??? test_physics.py      # 6-point physics, frame, CRC-16, and RK4 verification suite
??? docs/
?   ??? orbital_dashboard.png
?   ??? ballistic_dashboard.png
??? run_sim.py               # Simulation CLI, CSV exporter, and UDP streamer
??? requirements.txt
```

## Quickstart & Verification

```powershell
pip install -r requirements.txt

# Run 6-point physics & numerical verification suite
python tests/test_physics.py

# Run 2-stage orbital launch profile (Cape Canaveral default)
python run_sim.py --vehicle orbital

# Run high-speed ballistic profile (Grand Prairie, TX default)
python run_sim.py --vehicle ballistic

# Toggle individual physical perturbations or customize launch geometry
python run_sim.py --vehicle ballistic --lat 32.7459 --lon -96.9978 --azimuth 90 --no-wind
```

## Live System-of-Systems Demo (Two-Repo UDP Link)

Pair `flight-dynamics-sim` with [`sat-telemetry-link`](https://github.com/ilex-dallascollege-travis/sat-telemetry-link) to stream live binary CCSDS frames from the Python physics solver directly into the multi-threaded C++17 ground station:

```powershell
# Terminal 1 (C++ Ground Station ? sat-telemetry-link)
cd C:\dev\sat-telemetry-link
.\build\telemetry_engine.exe --listen 5005

# Terminal 2 (Python Physics Engine ? flight-dynamics-sim)
cd C:\dev\flight-dynamics-sim
python run_sim.py --vehicle ballistic --stream-udp 127.0.0.1:5005 --stream-hz 40 --stream-stride 10
```

As the ballistic vehicle passes through peak convective heating, the C++ ground station automatically validates every CRC-16 frame and logs real-time thermal threshold alerts to `logs/anomalies.jsonl`.

## Roadmap

- [x] **Milestone 1 (3-DOF Core):** RK4 integrator, ISA 1976 atmosphere, Mach drag polar, multi-stage propulsion, and dashboards
- [x] **Milestone 2 (Full Launch Environment):** WGS-84 $J_2$, rotating ECI/ECEF frame, jet-stream wind shear, aero-heating, and live CCSDS UDP link
- [ ] **Milestone 3 (Guidance & Intercept):** 3D Proportional Navigation (ProNav) interceptor engagement against a ballistic target
