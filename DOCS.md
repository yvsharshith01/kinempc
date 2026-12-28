# KineMPC — Technical Architecture, File Upload Guide & Verification Manual

This document explains **how KineMPC works end-to-end**, **which files you can upload**, **the 4 bundled demo files**, and **how to verify that every simulation result is physically authentic** rather than a canned visualization.

---

## 1. End-to-End Architecture Flow

```
  [RGB-D Depth Cloud] ──► Huber-Tukey IRLS SVD (perception.py) ──► Vision Covariance R_k
                                                                            │
  [Wheel / Joint Encoders] ─┐                                               ▼ (χ² NIS Gate)
  [6-Axis IMU Gyro Bias  ] ─┴─► Multi-Rate EKF (ekf.py) ──► Filtered State x̂, Covariance P, Load m̂
                                                                            │
                                                                            ▼
                                       Warm-Started Projected Gradient MPC (controllers.py)
                                        ├─ Hard Box Constraints: |a|≤2.8, |α|≤4.5, |τ|≤32 Nm
                                        ├─ Hinge Obstacle Keep-Out Safety Penalty
                                        └─ Adaptive Disturbance / Payload Feedforward
                                                                            │
                                                                            ▼
                        Starlette 20 Hz WebSocket Stream (/ws/telemetry) + Three.js Hardware Bay
```

### Core Modules
1. **`kinempc/perception.py` — Cluttered RGB-D Pose Recovery (`estimate_rgbd_pose`)**
   * Generates an asymmetric 8-point 3D fiducial target frame, adds controllable background outlier spikes (`vision_clutter`), lighting range noise (`lighting_var`), and temporary occlusion blackouts.
   * Runs 5 iterations of **Iteratively Reweighted Least Squares (Huber-Tukey) Kabsch SVD** registration, discarding false background rays and returning estimated $(x, y, z, \text{yaw})$, inlier percentage, and empirical covariance $R_k$.
2. **`kinempc/ekf.py` — Multi-Rate State Estimation (`RoverEKF`, `ArmEKF`)**
   * **`RoverEKF` (6 states: $[p_x, p_y, \theta, v, \omega, b_\omega]$):** Integrates wheel encoders and IMU gyro rate at 50 Hz while fusing asynchronous camera updates guarded by a $\chi^2$ **Normalized Innovation Squared (NIS)** outlier gate (`nis <= 12.5`) and Joseph-form covariance updates.
   * **`ArmEKF` (7 states: $[q_1, q_2, q_3, \dot{q}_1, \dot{q}_2, \dot{q}_3, \hat{m}_{\text{load}}]$):** Tracks articulated arm angles/velocities plus an augmented online **payload-mass observer** that adapts automatically when unexpected weight drops onto the gripper.
3. **`kinempc/controllers.py` — Benchmarking 3 Policies (`MPC`, `PID`, `RL`)**
   * **EKF + MPC (`RoverMPCController`, `ArmMPCController`):** Warm-starts from critically damped trajectory rollouts and executes move-blocked projected gradient descent with Armijo backtracking inside actuator box limits and obstacle barrier penalties.
   * **Cascaded PID Baseline (`RoverPIDController`, `ArmPIDController`):** Standard proportional-integral-derivative tracking without future horizon lookahead or online payload-mass estimation.
   * **Neural RL Policy (`RLPolicyController`):** `StandardScaler` + `MLPRegressor` (`scikit-learn`) actor trained offline on nominal state-action samples.
4. **`kinempc/simulator.py` — Dual-Mode Closed-Loop Physics Engine (`run_simulation_suite`)**
   * Runs `PID`, `EKF + MPC`, and `RL` side-by-side over 150 steps (`7.5 s` at `20 Hz`) under identical initial conditions, sensor noise seeds, obstacle layouts, camera occlusion windows (`t = 2.1..2.85 s`), and mid-run step weight shocks (`t = 3.0..3.2 s`).
5. **`kinempc/upload_analyzer.py` — CSV & JSON Ingestion Pipeline (`analyze_uploaded_file`)**
   * Parses custom mission plans or recorded sensor logs, runs a multi-substep `RoverEKF` audit on recorded logs, fits smooth `CubicSpline` trajectories through waypoints, and benchmarks all 3 controllers on the uploaded scenario.

---

## 2. What Files Can Be Submitted?

Open the **Stress Test Lab** tab (bottom floating dock) and drop any of the following file types into the upload box:

### Format A — Recorded Rover Sensor Telemetry Log (`.csv`)
Used when you want KineMPC to audit noisy sensor logs from a real robot or simulator (e.g., ROS2 bag export, PX4 CSV).
* **Required columns:** `px, py` (or `x, y`) reference / ground-truth coordinates (meters).
* **Optional sensor columns (triggers live EKF Log Audit):**
  * `t`: timestamp in seconds
  * `v_enc`: noisy wheel encoder linear speed (m/s)
  * `w_imu`: noisy IMU angular velocity with gyro drift (rad/s)
  * `vis_x, vis_y`: noisy camera/LiDAR pose measurements (meters, may contain spike glitches)

### Format B — Waypoint Trajectory Path (`.csv`)
* **Rover XY Path:** `x, y` (or `px, py`) columns with at least 3 points.
* **3-DOF Arm Joint Path:** `q1, q2, q3` joint angles in radians with at least 3 rows (auto-selects `3-DOF Arm` mode).

### Format C — Custom Mission Map + Obstacles (`.json`)
```json
{
  "name": "Custom Warehouse Slalom",
  "embodiment": "rover",
  "payload_step_kg": 2.4,
  "waypoints": [[-2.4, -0.8], [-0.9, -0.2], [0.6, -0.05], [2.4, 0.65]],
  "obstacles": [
    {"id": "pillar_1", "x": -1.15, "y": 0.56, "r": 0.24, "label": "Forklift Rack A"}
  ]
}
```
*(For `embodiment: "arm"`, pass 3-angle `[q1, q2, q3]` waypoints and obstacles using `x, z, r` workspace coordinates.)*

---

## 3. Included Demo Files (`demo_files/`)

Test every feature immediately by uploading any of these 4 files in **Stress Test Lab**:

| Demo File | Purpose | What to Expect When Uploaded |
| :--- | :--- | :--- |
| [01_rover_telemetry_with_glitch.csv](file:///d:/My_projects/Portfolio%20projects/09-kinempc/demo_files/01_rover_telemetry_with_glitch.csv) | 21-row recorded sensor log (`4 Hz`) with `+0.045 rad/s` gyro bias and **2 severe camera glitches** (`t=1.75 s`, `t=3.00 s`) | **EKF Log Audit** catches & rejects **2 outlier spikes**, dropping raw camera error from **~608 mm** down to **~27 mm** fused RMSE. |
| [02_rover_warehouse_chicane.json](file:///d:/My_projects/Portfolio%20projects/09-kinempc/demo_files/02_rover_warehouse_chicane.json) | Custom Rover slalom weaving around **4 pillars** with a `+2.4 kg` drag disturbance | **EKF + MPC** negotiates the chicane with **0 collisions**, while reactive PID/RL drift far wider under shock. |
| [03_arm_pick_and_place_joints.csv](file:///d:/My_projects/Portfolio%20projects/09-kinempc/demo_files/03_arm_pick_and_place_joints.csv) | 10-point `[q1, q2, q3]` CSV joint trajectory | Auto-switches UI to **3-DOF Arm** mode and cuts average tracking error cleanly compared to PID/RL. |
| [04_arm_keepout_heavy_payload.json](file:///d:/My_projects/Portfolio%20projects/09-kinempc/demo_files/04_arm_keepout_heavy_payload.json) | Custom 3-DOF Arm transfer past a red fixture sphere under a **+3.0 kg step payload drop** | Arm EKF observes the `+3.0 kg` extra load online in **Camera & Sensor Fusion** while clearing the fixture keep-out sphere safely. |

---

## 4. How to Validate Results & Verify Authenticity

Inside **Controller Scorecard**, KineMPC automatically evaluates live **Authenticity & Physics Validation Checks** on every run. Here is how to verify the system independently:

1. **Actuator Saturation Bounds Check:** Inspect **Path & Safety Limits → Motor Effort vs. Physical Hardware Limits**. Every MPC command strictly obeys hardware limits (`|a| ≤ 2.8 m/s²`, `|α| ≤ 4.5 rad/s²` for Rover; `|τ| ≤ 32 Nm` for Arm)—proving constrained optimization is enforced.
2. **NIS Outlier Rejection Proof:** Upload [01_rover_telemetry_with_glitch.csv](file:///d:/My_projects/Portfolio%20projects/09-kinempc/demo_files/01_rover_telemetry_with_glitch.csv). Verify in the receipt box that `EKF Fused RMSE` (`~27.5 mm`) is vastly lower than `Raw Vision RMSE` (`~608.6 mm`) and exactly `2` glitch frames are rejected.
3. **Shock Disturbance Rejection Proof:** In **Controller Scorecard**, inspect the tracking error curve around `t = 3.0–3.2 s` (dashed vertical line). PID sags sharply under extra unmodeled weight/drag, whereas **EKF + MPC** detects the disturbance and recovers cleanly.
4. **Online Payload Mass Convergence:** Switch to **3-DOF Arm** (or upload `04_arm_keepout_heavy_payload.json`) and open **Camera & Sensor Fusion**. Watch the orange `Est. Payload / Drag` line climb after `t = 3.0 s` to track the configured `+2.6 kg` or `+3.0 kg` shock mass.
5. **Real-Time Loop Headroom Check:** Confirm MPC `loop_freq_hz` consistently exceeds `20 Hz` (`~90–300+ Hz` real wall-clock solve rate, `3–10 ms` per step).

---

## 5. Transparency Audit: Numerical Solvers vs. Machine Learning

**Does KineMPC load any pre-trained external ML model files (`.pt`, `.onnx`, `.pkl`)?** **No.**
All perception, estimation, rigid-body dynamics, and optimal control run live from deterministic Python equations:

| Component | Computation Method | ML Checkpoint on Disk? | Runtime Calibration / Details |
| :--- | :--- | :---: | :--- |
| **RGB-D Pose Recovery** (`perception.py`) | Iteratively Reweighted Least Squares (Huber-Tukey) **Kabsch 3D SVD** (`np.linalg.svd`) | **None** | Pure numerical linear algebra over synthetic 8-point fiducial clouds |
| **State Estimation** (`ekf.py`) | **Extended Kalman Filter** with analytic Jacobians ($F$, $H$, `arm_jacobian`), Joseph-form $P$ update, and $\chi^2$ NIS outlier gate ($y^T S^{-1} y \le 12.5$) | **None** | Pure recursive Bayesian linear-Gaussian estimation + disturbance observer |
| **Constrained MPC** (`controllers.py`) | Move-blocked **Projected Gradient Descent** with Armijo line search over a finite $H$-step dynamics rollout | **None** | Enforces box bounds (`\|a\| ≤ 2.8`, `\|α\| ≤ 4.5`, `\|τ\| ≤ 32 Nm`) & obstacle barrier hinges |
| **PID Baseline** (`controllers.py`) | Classical cascaded / joint-space PID + anti-windup | **None** | Fixed-gain benchmark lacking future lookahead or load adaptation |
| **RL Policy Baseline** (`controllers.py`) | `sklearn` `Pipeline([StandardScaler(), MLPRegressor(24, 16)])` | **None on disk** | Trained in-memory once per session (`_RL_CACHE`) on 900 synthetic state-action samples |

---

## 6. Reference Definition & Exact Scoring Equations

### Where the Reference Comes From
* **Built-In Demo:** Generated analytically (`_rover_reference` S-curve around 3 pillars; `_arm_reference` sinusoidal joint transfer around 1 fixture keep-out sphere).
* **Uploaded Waypoints (`.json` or `.csv` `x,y` / `q1,q2,q3`):** Your uploaded points are fit with `scipy.interpolate.CubicSpline` (using cubic ease-in-out progress $s(u)=3u^2-2u^3$) across 150 ticks (`7.5 s` at `20 Hz`).
* **Uploaded Telemetry Log (`.csv` with `t, px, py, v_enc, w_imu, vis_x, vis_y`):** `px, py` act as ground-truth reference coordinates for scoring both raw vision error and `RoverEKF` fused output, and then serve as the target route for `PID` / `MPC` / `RL` comparison.

### Mathematical Basis Used in `_compute_metrics` (`simulator.py`)
1. **Tracking RMSE ($\text{mm}$):** $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{k=1}^N \|p_{\text{true}}(t_k) - p_{\text{ref}}(t_k)\|_2^2} \times 1000$
2. **Minimum Clearance ($\text{mm}$) & Collisions:** $\min_k \big(\text{dist}(p_{\text{true}}, o) - (r_o + r_{\text{robot}})\big) \times 1000$ where $r_{\text{rover}}=0.24\,\text{m}$; any tick $<0.0\,\text{mm}$ increments `collisions`.
3. **Shock Recovery & Settling Time ($\text{s}$):** Elapsed seconds after `t = 3.0 s` (Arm) or `t = 3.2 s` (Rover) until tracking error remains $\le 55\,\text{mm}$.
4. **Loop Frequency ($\text{Hz}$):** $1000 / \overline{t}_{\text{solver, ms}}$ measured via `time.perf_counter()` around every control call.
5. **Composite Task Success Score ($\%$):** Starts at $100\%$, subtracts $\min(55, 22\times\text{collisions})$, excess RMSE penalty above $50\,\text{mm}$, and terminal error penalty above $80\,\text{mm}$, clipped to $[12.0, 99.6]$.

---

## 7. Running & Testing Locally

```powershell
cd "d:\My_projects\Portfolio projects\09-kinempc"

# Start live ASGI & 20 Hz WebSocket server on port 8009
python -m kinempc.server
# Open http://127.0.0.1:8009 in your browser

# Run automated unit, upload, HTTP, and WebSocket verification suite
python -m unittest discover -s tests -v
```
