# KineMPC — Vision-Guided Robotics Perception, Multi-Rate EKF & Constrained MPC Studio

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Robotics](https://img.shields.io/badge/Robotics-Kabsch%20SVD%20%7C%20EKF%20%7C%20MPC-EA580C?style=flat-square)](kinempc/controllers.py)
[![3D Studio](https://img.shields.io/badge/UI-Three.js%203D%20Proving%20Ground-10B981?style=flat-square)](frontend/index.html)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

> **Full Technical Manual:** See [DOCS.md](DOCS.md) for mathematical pipeline equations, CSV/JSON upload schemas, the 4 bundled `demo_files/`, and authenticity verification checks.

**KineMPC** is a real-time **Perception → Multi-Rate EKF → Constrained Receding-Horizon MPC** closed-loop robotics simulation, sensor-log analyzer, and **20 Hz Three.js 3D Telemetry Studio** supporting two robot embodiments:
1. **Autonomous Differential-Drive Rover** navigating obstacle corridors under wheel encoder slip, IMU gyro drift, camera clutter/blackouts, and step payload drag shocks.
2. **3-DOF Articulated Robotic Manipulator** executing trajectory tracking around keep-out zones under sudden step payload drops with online payload-mass estimation.

---

## System Architecture

```mermaid
flowchart LR
    C["RGB-D Depth Cloud"] --> P["Huber-Tukey IRLS<br/>Kabsch 3D SVD Pose"]
    P -- "χ² NIS Outlier Gate (≤ 12.5)" --> E["Multi-Rate EKF<br/>RoverEKF (6-State) · ArmEKF (7-State + m̂_load)"]
    S["Wheel / Joint Encoders<br/>+ 6-Axis IMU"] --> E
    E --> M["Projected Gradient MPC<br/>Actuator Bounds + Obstacle Keep-Out Hinges"]
    M --> B["Benchmark Arena<br/>EKF+MPC vs. Cascaded PID vs. MLP RL Policy"]
    B --> W["Starlette 20 Hz WebSocket + Three.js 3D Studio<br/>& CSV/JSON Log Upload Analyzer"]
```

---

## Key Engineering Highlights

- **Outlier-Resistant RGB-D Perception ([perception.py](kinempc/perception.py)):** 5-iteration Huber-Tukey IRLS Kabsch SVD registration over 8-point 3D fiducials rejects cluttered background outlier spikes and returns empirical covariance $R_k$.
- **Multi-Rate State & Disturbance Estimation ([ekf.py](kinempc/ekf.py)):**
  - `RoverEKF` (`[px, py, θ, v, ω, b_ω]`) fuses 50 Hz odometry/IMU with asynchronous camera updates guarded by a $\chi^2$ Normalized Innovation Squared (NIS) gate (`~608 mm` raw vision error reduced to `~27 mm` fused RMSE on glitch log `demo_files/01_rover_telemetry_with_glitch.csv`).
  - `ArmEKF` (`[q1, q2, q3, q̇1, q̇2, q̇3, m̂_load]`) estimates unexpected gripper payload drops online for adaptive feedforward compensation.
- **Constrained Receding-Horizon Control ([controllers.py](kinempc/controllers.py)):** Move-blocked Projected Gradient Descent with Armijo backtracking strictly enforces hardware limits (`|a| ≤ 2.8 m/s²`, `|α| ≤ 4.5 rad/s²`, `|τ| ≤ 32 Nm`) and obstacle keep-out barrier penalties, benchmarked side-by-side against **Cascaded PID** and a **Neural MLP RL Policy**.
- **Interactive 3D Studio & Upload Analyzer ([upload_analyzer.py](kinempc/upload_analyzer.py)):** Drag-and-drop `.csv` sensor logs, `.csv` waypoint trajectories, or `.json` obstacle missions in the **Stress Test Lab** tab—or test immediately with the 4 bundled files in [demo_files/](demo_files/).

---

## Repository Structure

```text
kinempc/
├── demo_files/
│   ├── 01_rover_telemetry_with_glitch.csv   # 4 Hz sensor log with 2 severe camera glitches
│   ├── 02_rover_warehouse_chicane.json      # 4-pillar rover slalom + 2.4 kg drag shock
│   ├── 03_arm_pick_and_place_joints.csv     # 3-DOF arm [q1, q2, q3] joint trajectory
│   └── 04_arm_keepout_heavy_payload.json    # Arm keep-out transfer + 3.0 kg payload drop
├── frontend/                                # Three.js 3D Proving Ground & 5-Tab Mission Dock
├── kinempc/
│   ├── perception.py                        # Cluttered RGB-D simulator & Huber-Tukey Kabsch SVD
│   ├── ekf.py                               # RoverEKF (NIS gate) & ArmEKF (payload observer)
│   ├── controllers.py                       # EKF+MPC, Cascaded PID & MLP RL policies
│   ├── simulator.py                         # Closed-loop 20 Hz physics & authenticity checks
│   ├── upload_analyzer.py                   # CSV/JSON telemetry & mission upload analyzer
│   └── server.py                            # Starlette HTTP + 20 Hz WebSocket server (Port 8009)
├── tests/
│   └── test_kinempc.py                      # Perception, EKF, MPC, upload & WebSocket tests
├── DOCS.md                                  # Mathematical pipeline & verification manual
├── LICENSE
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full verification suite (Perception, EKF, MPC, 4 demo uploads & WebSocket)
python -m unittest discover -s tests -v

# 3. Launch the 3D Robotics Telemetry Studio
python -m kinempc.server
# Open http://127.0.0.1:8009
```

---

## Author

Built by **YVS Harshith** — Robotics Perception, Optimal Control & Sensor Fusion.
