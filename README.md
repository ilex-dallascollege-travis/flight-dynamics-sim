# flight-dynamics-sim

A modular 3-DOF aerospace trajectory, flight-dynamics, and 3D Proportional Navigation (ProNav) guidance simulator in Python modeling orbital launches, ballistic boosters, and hit-to-kill missile defense engagements?with live binary CCSDS telemetry streaming into [`sat-telemetry-link`](https://github.com/ilex-dallascollege-travis/sat-telemetry-link).

> **Scope:** Built strictly from open aerospace engineering standards and textbooks (US Standard Atmosphere 1976, WGS-84 geodesy, classical astrodynamics, Augmented Proportional Navigation, and CCSDS 133.0-B-2).

## 3D ProNav Interceptor Engagement

![3D ProNav Interceptor Engagement Dashboard](docs/intercept_dashboard.png)

## Physics & GNC Modules

| Module | Implemented Effects |
| :--- | :--- |
| **Integrator (`core/integrator.py`)** | Fixed-step 4th-order Runge-Kutta (RK4) 3D state propagation validated for 1-orbit energy conservation (`< 1e-6` relative drift) |
| **Gravity (`physics/gravity.py`)** | Inverse-square two-body gravity plus WGS-84 $J_2$ oblateness perturbation ($J_2 = 1.08262668 \times 10^{-3}$) |
| **Reference Frames (`core/frames.py`)** | ECI/ECEF coordinate transforms, launch-site latitude velocity boost ($\vec{\omega}_E \times \vec{r}$), rotating-frame ground track, and configurable launch azimuth |
| **Atmosphere (`physics/atmosphere.py`)** | 7-layer US Standard Atmosphere 1976 (density, pressure, temperature, speed of sound) with exponential mesopause-to-vacuum transition |
| **Aerodynamics (`physics/aerodynamics.py`)** | Mach-dependent drag polar $C_D(M)$ with transonic wave-drag rise, dynamic pressure ($q$ / Max-Q), altitude-layered jet-stream wind shear, and Sutton-Graves convective aero-heating |
| **Propulsion & Staging (`sim/vehicle.py`)** | Altitude-compensated nozzle thrust ($F_{\text{vac}}$ to $F_{\text{sl}}$), continuous mass depletion, multi-stage jettison, and separation coast delays |
| **Guidance (`guidance/pronav.py`, `sim/intercept.py`)** | 3D Augmented Proportional Navigation (APN) with lateral G-limit saturation, 1,000 Hz adaptive terminal endgame stepping, exact analytical CPA miss distance, and evasive target stress-testing |
| **Telemetry Link (`core/ccsds_stream.py`)** | Real-time 20-byte big-endian CCSDS binary packet encoder with CRC-16/CCITT-FALSE streaming over UDP (`APID 0x301` launch / `APID 0x302` intercept) |

## Orbital & Ballistic Flight Profiles

![Orbital 3-DOF Trajectory Dashboard](docs/orbital_dashboard.png)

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
??? guidance/
?   ??? pronav.py            # 3D Augmented ProNav law & analytical CPA solver
??? sim/
?   ??? vehicle.py           # Multi-stage orbital & ballistic presets
?   ??? intercept.py         # Coupled 13-state interceptor vs. ballistic target engagement
??? analysis/
?   ??? plot_flight.py       # 4-panel orbital/ballistic trajectory dashboard
?   ??? plot_intercept.py    # 4-panel ProNav engagement & guidance dashboard
??? tests/
?   ??? test_physics.py      # 8-point physics, frame, CRC-16, RK4, and Hit-to-Kill suite
??? docs/
?   ??? intercept_dashboard.png
?   ??? orbital_dashboard.png
?   ??? ballistic_dashboard.png
??? run_sim.py               # Simulation CLI, CSV exporter, and live UDP streamer
??? requirements.txt
```

## Quickstart & Verification

```powershell
pip install -r requirements.txt

# Run 8-point physics, RK4 conservation, and Hit-to-Kill verification suite
python tests/test_physics.py

# Run 3D ProNav interceptor engagement (baseline & 3g evasive target stress test)
python run_sim.py --vehicle intercept
python run_sim.py --vehicle intercept --evasive-g 3.0

# Run 2-stage orbital launch or ballistic profile
python run_sim.py --vehicle orbital
python run_sim.py --vehicle ballistic --lat 32.7459 --lon -96.9978 --azimuth 90
```

## Live System-of-Systems Demo (Two-Repo UDP Link)

Pair `flight-dynamics-sim` with [`sat-telemetry-link`](https://github.com/ilex-dallascollege-travis/sat-telemetry-link) to stream live binary CCSDS frames from the Python physics/guidance solver directly into the multi-threaded C++17 ground station:

```powershell
# Terminal 1 (C++ Ground Station ? sat-telemetry-link)
cd C:\dev\sat-telemetry-link
.\build\telemetry_engine.exe --listen 5005

# Terminal 2 (Python Physics/GNC Engine ? flight-dynamics-sim)
cd C:\dev\flight-dynamics-sim
python run_sim.py --vehicle intercept --stream-udp 127.0.0.1:5005 --stream-hz 40 --stream-stride 5
```

## Roadmap

- [x] **Milestone 1 (3-DOF Core):** RK4 integrator, ISA 1976 atmosphere, Mach drag polar, multi-stage propulsion, and dashboards
- [x] **Milestone 2 (Full Launch Environment):** WGS-84 $J_2$, rotating ECI/ECEF frame, jet-stream wind shear, aero-heating, and live CCSDS UDP link
- [x] **Milestone 3 (Guidance & Intercept):** 3D Augmented ProNav interceptor engagement with 1,000 Hz terminal stepping and exact CPA solver
