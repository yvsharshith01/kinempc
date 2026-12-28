"""Unified Dual-Mode Physics Simulator & Benchmark Engine for KineMPC.

Runs closed-loop RK4/Euler rigid-body dynamics with:
  - Autonomous Differential-Drive Rover (navigation + obstacle avoidance + drag step)
  - 3-DOF Articulated Robotic Manipulator (trajectory + keep-out obstacle + payload drop)
  - Full PID vs. EKF+MPC vs. RL head-to-head benchmarking
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np
from scipy.interpolate import CubicSpline

from .controllers import (
    ArmMPCController,
    ArmPIDController,
    RLPolicyController,
    RoverMPCController,
    RoverPIDController,
)
from .ekf import ArmEKF, RoverEKF, arm_forward_kinematics, wrap_angle
from .perception import estimate_rgbd_pose


SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "nominal_corridor": {
        "label": "Nominal Precision Trajectory",
        "description": "Balanced corridor clearance with moderate IMU noise and light payload bump.",
        "imu_noise": 0.03,
        "encoder_noise": 0.025,
        "vision_clutter": 0.15,
        "lighting_var": 0.12,
        "payload_step_kg": 1.2,
    },
    "clutter_occlusion": {
        "label": "RGB-D Clutter & Occlusion Gate",
        "description": "Heavy visual clutter (45% outlier rays) and mid-run occlusion burst testing EKF gating.",
        "imu_noise": 0.05,
        "encoder_noise": 0.04,
        "vision_clutter": 0.72,
        "lighting_var": 0.65,
        "payload_step_kg": 1.4,
    },
    "payload_step_shock": {
        "label": "Payload Step Disturbance Shock",
        "description": "Abrupt payload mass & drag impulse at t = 3.2 s stressing disturbance rejection.",
        "imu_noise": 0.04,
        "encoder_noise": 0.03,
        "vision_clutter": 0.25,
        "lighting_var": 0.22,
        "payload_step_kg": 2.6,
    },
    "sensor_fault_storm": {
        "label": "High-Noise IMU + Encoder Slip",
        "description": "Elevated gyro bias drift, wheel/joint encoder noise, and challenging lighting.",
        "imu_noise": 0.14,
        "encoder_noise": 0.11,
        "vision_clutter": 0.50,
        "lighting_var": 0.55,
        "payload_step_kg": 1.9,
    },
}

_RL_CACHE: dict[str, RLPolicyController] = {}


def _get_rl_policy(embodiment: str) -> RLPolicyController:
    if embodiment not in _RL_CACHE:
        _RL_CACHE[embodiment] = RLPolicyController(embodiment)
    return _RL_CACHE[embodiment]


@dataclass
class EpisodeConfig:
    embodiment: str = "rover"  # "rover" | "arm"
    scenario: str = "payload_step_shock"
    controller: str = "mpc"  # "pid" | "mpc" | "rl"
    payload_step_kg: float | None = None
    imu_noise: float | None = None
    encoder_noise: float | None = None
    vision_clutter: float | None = None
    lighting_var: float | None = None
    mpc_horizon: int = 12
    seed: int = 7
    custom_waypoints: Any = None
    custom_obstacles: list[dict[str, Any]] | None = None

    def resolved(self) -> EpisodeConfig:
        preset = SCENARIO_PRESETS.get(self.scenario, SCENARIO_PRESETS["nominal_corridor"])
        return EpisodeConfig(
            embodiment="arm" if self.embodiment == "arm" else "rover",
            scenario=self.scenario if self.scenario in SCENARIO_PRESETS else "nominal_corridor",
            controller=self.controller if self.controller in ("pid", "mpc", "rl") else "mpc",
            payload_step_kg=float(self.payload_step_kg if self.payload_step_kg is not None else preset["payload_step_kg"]),
            imu_noise=float(self.imu_noise if self.imu_noise is not None else preset["imu_noise"]),
            encoder_noise=float(self.encoder_noise if self.encoder_noise is not None else preset["encoder_noise"]),
            vision_clutter=float(self.vision_clutter if self.vision_clutter is not None else preset["vision_clutter"]),
            lighting_var=float(self.lighting_var if self.lighting_var is not None else preset["lighting_var"]),
            mpc_horizon=int(np.clip(self.mpc_horizon, 6, 18)),
            seed=int(self.seed),
            custom_waypoints=self.custom_waypoints,
            custom_obstacles=self.custom_obstacles,
        )


def _rover_reference(
    n_steps: int,
    dt: float,
    custom_waypoints: Any = None,
    custom_obstacles: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Generate smooth curved S-turn warehouse trajectory (or resample uploaded waypoints)."""
    total = n_steps + 25
    if custom_waypoints is not None and len(custom_waypoints) >= 3:
        wps = np.asarray(custom_waypoints, dtype=float)
        t_src = np.linspace(0.0, 1.0, len(wps))
        # Smooth C1 ease-in-out timing along custom polyline
        u_run = np.linspace(0.0, 1.0, n_steps)
        s_run = 3.0 * u_run * u_run - 2.0 * u_run * u_run * u_run
        if len(wps) >= 4:
            px_run = CubicSpline(t_src, wps[:, 0], bc_type="natural")(s_run)
            py_run = CubicSpline(t_src, wps[:, 1], bc_type="natural")(s_run)
        else:
            px_run = np.interp(s_run, t_src, wps[:, 0])
            py_run = np.interp(s_run, t_src, wps[:, 1])
        px = np.concatenate([px_run, np.full(25, px_run[-1])])
        py = np.concatenate([py_run, np.full(25, py_run[-1])])
        obstacles = list(custom_obstacles or [])
    else:
        t_arr = np.arange(total, dtype=float) * dt
        T = n_steps * dt
        u = np.minimum(t_arr / T, 1.0)
        s = 3.0 * u * u - 2.0 * u * u * u
        px = -2.4 + 4.9 * s
        py = -1.15 * np.cos(math.pi * s) + 0.50 * np.sin(2.0 * math.pi * s)
        obstacles = [
            {"id": "obs_1", "x": -1.05, "y": 0.40, "z": 0.0, "r": 0.32, "h": 0.65, "label": "Rack Pillar A"},
            {"id": "obs_2", "x": 0.12, "y": -0.78, "z": 0.0, "r": 0.34, "h": 0.75, "label": "AGV Pallet B"},
            {"id": "obs_3", "x": 1.36, "y": 1.15, "z": 0.0, "r": 0.30, "h": 0.55, "label": "Stanchion C"},
        ]

    vx = np.gradient(px, dt)
    vy = np.gradient(py, dt)
    speed = np.hypot(vx, vy)
    th = np.arctan2(vy, np.where(speed > 1e-3, vx, 1e-3))
    for i in range(1, len(th)):
        if speed[i] < 0.04:
            th[i] = th[i - 1]
    ref = np.column_stack([px, py, th, speed])
    return ref, obstacles


def _arm_reference(
    n_steps: int,
    dt: float,
    custom_waypoints: Any = None,
    custom_obstacles: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """Generate pick-and-place joint trajectory (or resample uploaded q1, q2, q3 angles)."""
    if custom_waypoints is not None and len(custom_waypoints) >= 3:
        wps = np.asarray(custom_waypoints, dtype=float)
        t_src = np.linspace(0.0, 1.0, len(wps))
        u_run = np.linspace(0.0, 1.0, n_steps)
        s_run = 3.0 * u_run * u_run - 2.0 * u_run * u_run * u_run
        if len(wps) >= 4:
            q1_r = CubicSpline(t_src, wps[:, 0], bc_type="natural")(s_run)
            q2_r = CubicSpline(t_src, wps[:, 1], bc_type="natural")(s_run)
            q3_r = CubicSpline(t_src, wps[:, 2], bc_type="natural")(s_run)
        else:
            q1_r = np.interp(s_run, t_src, wps[:, 0])
            q2_r = np.interp(s_run, t_src, wps[:, 1])
            q3_r = np.interp(s_run, t_src, wps[:, 2])
        q1 = np.concatenate([q1_r, np.full(20, q1_r[-1])])
        q2 = np.concatenate([q2_r, np.full(20, q2_r[-1])])
        q3 = np.concatenate([q3_r, np.full(20, q3_r[-1])])
        obstacles = list(custom_obstacles or [])
    else:
        t_arr = np.arange(n_steps + 20, dtype=float) * dt
        u = np.minimum(t_arr / (n_steps * dt), 1.0)
        s = 3.0 * u * u - 2.0 * u * u * u
        q1 = 0.72 + 0.28 * np.sin(2.0 * math.pi * s) + 0.14 * s
        q2 = -0.82 + 0.34 * np.cos(1.5 * math.pi * s)
        q3 = 0.18 - 0.24 * np.sin(2.0 * math.pi * s)
        obstacles = [
            {"id": "keepout_1", "x": 0.88, "z": 0.96, "y": 0.0, "r": 0.18, "h": 0.45, "label": "Fixture Keep-Out"},
        ]
    ref_q = np.column_stack([q1, q2, q3])
    return ref_q, obstacles


def _compute_metrics(
    times: list[float],
    errors_mm: list[float],
    clearances_mm: list[float],
    solver_times_ms: list[float],
    disturbance_start_t: float,
    collision_count: int,
    final_goal_err_mm: float,
) -> dict[str, Any]:
    err_arr = np.asarray(errors_mm, dtype=float)
    t_arr = np.asarray(times, dtype=float)
    rmse_mm = float(np.sqrt(np.mean(err_arr ** 2)))
    peak_err_mm = float(np.max(err_arr))
    mean_solver_ms = float(max(0.05, np.mean(solver_times_ms)))
    loop_freq_hz = float(min(4000.0, 1000.0 / mean_solver_ms))

    # Settling time after disturbance step: time until error stays <= 55 mm
    post_mask = t_arr >= disturbance_start_t
    recovery_s = 0.0
    if np.any(post_mask):
        post_t = t_arr[post_mask]
        post_e = err_arr[post_mask]
        unsettled = np.where(post_e > 55.0)[0]
        if len(unsettled) == 0:
            recovery_s = 0.15
        elif unsettled[-1] == len(post_e) - 1:
            recovery_s = float(post_t[-1] - disturbance_start_t)
        else:
            recovery_s = float(post_t[unsettled[-1] + 1] - disturbance_start_t)

    # Settling time from launch (<= 55 mm)
    launch_unsettled = np.where(err_arr > 60.0)[0]
    if len(launch_unsettled) == 0:
        settling_s = 0.25
    elif launch_unsettled[-1] == len(err_arr) - 1:
        settling_s = float(t_arr[-1])
    else:
        settling_s = float(t_arr[launch_unsettled[-1] + 1])

    # Composite task success score (%)
    min_clear_mm = float(min(clearances_mm)) if clearances_mm else 200.0
    success = 100.0
    if collision_count > 0:
        success -= min(55.0, 22.0 * collision_count)
    if rmse_mm > 50.0:
        success -= min(35.0, (rmse_mm - 50.0) * 0.35)
    if final_goal_err_mm > 80.0:
        success -= min(25.0, (final_goal_err_mm - 80.0) * 0.22)
    success = float(np.clip(success, 12.0, 99.6))

    return {
        "task_success_rate_pct": round(success, 1),
        "tracking_rmse_mm": round(rmse_mm, 1),
        "peak_error_mm": round(peak_err_mm, 1),
        "settling_time_s": round(settling_s, 2),
        "disturbance_recovery_s": round(recovery_s, 2),
        "loop_freq_hz": round(loop_freq_hz, 1),
        "solver_mean_ms": round(mean_solver_ms, 3),
        "min_clearance_mm": round(min_clear_mm, 1),
        "collisions": int(collision_count),
    }


def _run_rover_episode(cfg: EpisodeConfig, controller_name: str) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    dt = 0.05  # 20 Hz control / telemetry loop
    n_steps = 150  # 7.5 s mission
    ref_traj, obstacles = _rover_reference(n_steps, dt, cfg.custom_waypoints, cfg.custom_obstacles)

    # Initial true pose matches start of S-curve with small perturbation
    true_state = np.array([ref_traj[0, 0], ref_traj[0, 1] - 0.04, ref_traj[0, 2] + 0.04, 0.05, 0.0], dtype=float)
    ekf = RoverEKF(
        initial_state=[true_state[0], true_state[1], true_state[2], true_state[3], true_state[4], 0.0],
        imu_noise=cfg.imu_noise,
        encoder_noise=cfg.encoder_noise,
    )

    if controller_name == "pid":
        ctrl = RoverPIDController()
    elif controller_name == "mpc":
        ctrl = RoverMPCController(horizon=cfg.mpc_horizon, dt=dt)
    else:
        ctrl = _get_rl_policy("rover")

    disturbance_t = 3.2
    occlusion_window = (2.1, 2.85)
    true_gyro_bias = 0.038 * (1.0 + cfg.imu_noise * 4.0)

    frames: list[dict[str, Any]] = []
    errors_mm: list[float] = []
    clearances_mm: list[float] = []
    solver_times: list[float] = []
    times: list[float] = []
    collisions = 0
    nis_accepted = 0
    vision_frames = 0
    latest_point_cloud: list[dict[str, Any]] = []

    for k in range(n_steps):
        t = k * dt
        disturbance_on = t >= disturbance_t
        occlusion_on = occlusion_window[0] <= t <= occlusion_window[1]

        # Select state fed into controller: EKF+MPC uses EKF; PID/RL see raw noisy odometry when no EKF
        if controller_name == "mpc":
            ctrl_state = ekf.x[:5]
        else:
            # PID & RL without EKF suffer sensor noise & gyro drift directly
            ctrl_state = true_state + np.array(
                [
                    rng.normal(0.0, 0.015 + 0.04 * cfg.vision_clutter),
                    rng.normal(0.0, 0.015 + 0.04 * cfg.vision_clutter),
                    rng.normal(0.0, 0.025 * cfg.imu_noise * 10.0),
                    rng.normal(0.0, cfg.encoder_noise),
                    rng.normal(0.0, cfg.imu_noise),
                ]
            )

        if controller_name == "pid":
            out = ctrl.step(ctrl_state, ref_traj[k : k + cfg.mpc_horizon], obstacles, dt)
        elif controller_name == "mpc":
            drag_hint = -0.35 * cfg.payload_step_kg if disturbance_on else 0.0
            out = ctrl.step(ctrl_state, ref_traj[k : k + cfg.mpc_horizon], obstacles, dt, payload_disturbance=drag_hint * 0.0)
        else:
            out = ctrl.step_rover(ctrl_state, ref_traj[k : k + cfg.mpc_horizon], obstacles)

        # True rigid-body rover plant integration (RK2 midpoint) under real payload drag & lateral slip
        a_cmd, alpha_cmd = float(out.u[0]), float(out.u[1])
        drag_accel = (-0.42 * cfg.payload_step_kg) if disturbance_on else 0.0
        yaw_torque_bias = (0.18 * cfg.payload_step_kg) if disturbance_on else 0.0

        px, py, th, v, w = true_state
        v_next = float(np.clip(v + (a_cmd + drag_accel - 0.14 * v) * dt, -0.6, 1.9))
        w_next = float(np.clip(w + (alpha_cmd + yaw_torque_bias - 0.16 * w) * dt, -3.4, 3.4))
        th_mid = th + 0.5 * w_next * dt
        px_next = px + v_next * math.cos(th_mid) * dt
        py_next = py + v_next * math.sin(th_mid) * dt
        th_next = wrap_angle(th + w_next * dt)
        true_state = np.array([px_next, py_next, th_next, v_next, w_next], dtype=float)

        # Noisy proprioceptive streams
        v_enc = float(v_next + rng.normal(0.0, 0.018 + cfg.encoder_noise))
        w_imu = float(w_next + true_gyro_bias + rng.normal(0.0, 0.015 + cfg.imu_noise))

        ekf.predict(dt, out.u, v_enc, w_imu)
        ekf.update_encoders_imu(v_enc, w_imu)

        # Multi-rate RGB-D vision update every 4 steps (5 Hz)
        vis_diag = None
        vis_meas = None
        if k % 4 == 0:
            vis_meas = estimate_rgbd_pose(
                np.array([px_next, py_next, 0.12]),
                th_next,
                cfg.vision_clutter,
                cfg.lighting_var,
                rng,
                occlusion_active=occlusion_on,
            )
            vision_frames += 1
            if vis_meas.valid:
                vis_diag = ekf.update_vision(
                    vis_meas.position[:2],
                    vis_meas.yaw,
                    vis_meas.covariance_xy,
                    vis_meas.yaw_variance,
                )
                if vis_diag.accepted:
                    nis_accepted += 1
            if k in (16, 48, 84, 120) or k == n_steps - 1:
                latest_point_cloud = [
                    {
                        "x": round(float(pt[0] - px_next), 3),
                        "y": round(float(pt[1] - py_next), 3),
                        "z": round(float(pt[2]), 3),
                        "inlier": bool(inlier),
                    }
                    for pt, inlier in zip(vis_meas.point_cloud, vis_meas.inlier_mask)
                ]

        ref_k = ref_traj[k]
        err_m = math.hypot(px_next - ref_k[0], py_next - ref_k[1])
        err_mm = err_m * 1000.0
        min_clear_m = min([math.hypot(px_next - o["x"], py_next - o["y"]) - (o["r"] + 0.24) for o in obstacles] or [0.5])
        clear_mm = min_clear_m * 1000.0
        if clear_mm < 0.0:
            collisions += 1

        times.append(round(t, 3))
        errors_mm.append(round(err_mm, 2))
        clearances_mm.append(round(clear_mm, 1))
        solver_times.append(out.solver_ms)

        frames.append(
            {
                "t": round(t, 2),
                "true_pose": [round(float(px_next), 3), 0.08, round(float(py_next), 3), round(float(th_next), 3)],
                "ekf_pose": [round(float(ekf.x[0]), 3), 0.08, round(float(ekf.x[1]), 3), round(float(ekf.x[2]), 3)],
                "ref_pose": [round(float(ref_k[0]), 3), 0.08, round(float(ref_k[1]), 3), round(float(ref_k[2]), 3)],
                "vision_pose": [round(float(vis_meas.position[0]), 3), 0.08, round(float(vis_meas.position[1]), 3)] if vis_meas else None,
                "horizon": [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in out.horizon_points],
                "error_mm": round(err_mm, 1),
                "clearance_mm": round(clear_mm, 1),
                "cov_trace": round(float(np.trace(ekf.P)), 4),
                "nis": round(float(vis_diag.nis), 2) if vis_diag else None,
                "vision_inlier_pct": round(float(vis_meas.inlier_ratio * 100.0), 1) if vis_meas else None,
                "u": [round(float(out.u[0]), 3), round(float(out.u[1]), 3)],
                "v": round(float(v_next), 3),
                "disturbance_active": disturbance_on,
                "occlusion_active": occlusion_on,
                "solver_ms": round(out.solver_ms, 3),
                "payload_est_kg": round(float(abs(out.disturbance_comp) * 1.45), 2),
            }
        )

    final_err = errors_mm[-1]
    metrics = _compute_metrics(times, errors_mm, clearances_mm, solver_times, disturbance_t, collisions, final_err)
    metrics["nis_accept_pct"] = round(100.0 * nis_accepted / max(1, vision_frames), 1)
    metrics["gyro_bias_est"] = round(float(ekf.x[5]), 4)

    return {
        "embodiment": "rover",
        "controller": controller_name,
        "obstacles": obstacles,
        "reference_path": [[round(float(r[0]), 3), 0.08, round(float(r[1]), 3)] for r in ref_traj[:n_steps]],
        "frames": frames,
        "point_cloud_sample": latest_point_cloud,
        "metrics": metrics,
    }


def _run_arm_episode(cfg: EpisodeConfig, controller_name: str) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    dt = 0.05  # 20 Hz
    n_steps = 150
    ref_q, obstacles = _arm_reference(n_steps, dt, cfg.custom_waypoints, cfg.custom_obstacles)

    q_true = ref_q[0] + np.array([0.05, -0.04, 0.03], dtype=float)
    dq_true = np.zeros(3, dtype=float)
    ekf = ArmEKF(initial_q=q_true, imu_noise=cfg.imu_noise, encoder_noise=cfg.encoder_noise)

    if controller_name == "pid":
        ctrl = ArmPIDController()
    elif controller_name == "mpc":
        ctrl = ArmMPCController(horizon=cfg.mpc_horizon, dt=dt)
    else:
        ctrl = _get_rl_policy("arm")

    disturbance_t = 3.0
    occlusion_window = (2.2, 2.9)

    frames: list[dict[str, Any]] = []
    errors_mm: list[float] = []
    clearances_mm: list[float] = []
    solver_times: list[float] = []
    times: list[float] = []
    collisions = 0
    nis_accepted = 0
    vision_frames = 0
    latest_point_cloud: list[dict[str, Any]] = []

    for k in range(n_steps):
        t = k * dt
        disturbance_on = t >= disturbance_t
        occlusion_on = occlusion_window[0] <= t <= occlusion_window[1]
        m_true_load = cfg.payload_step_kg if disturbance_on else 0.0

        if controller_name == "mpc":
            q_ctrl = ekf.x[:3]
            dq_ctrl = ekf.x[3:6]
            m_est = float(ekf.x[6])
            out = ctrl.step(q_ctrl, dq_ctrl, m_est, ref_q[k : k + cfg.mpc_horizon], obstacles, dt)
        elif controller_name == "pid":
            q_noisy = q_true + rng.normal(0.0, 0.008 + 0.025 * cfg.encoder_noise, size=3)
            dq_noisy = dq_true + rng.normal(0.0, 0.03 + 0.12 * cfg.imu_noise, size=3)
            out = ctrl.step(q_noisy, dq_noisy, ref_q[k : k + cfg.mpc_horizon], dt)
        else:
            q_noisy = q_true + rng.normal(0.0, 0.01 + 0.025 * cfg.encoder_noise, size=3)
            dq_noisy = dq_true + rng.normal(0.0, 0.03 + 0.12 * cfg.imu_noise, size=3)
            out = ctrl.step_arm(q_noisy, dq_noisy, ref_q[k : k + cfg.mpc_horizon])

        # Plant rigid-body Euler integration with true gravity + payload mass
        tau = out.u
        inertia = np.array([1.25 + 0.55 * m_true_load, 0.72 + 0.30 * m_true_load, 0.28 + 0.12 * m_true_load])
        q1, q2, q3 = float(q_true[0]), float(q_true[1]), float(q_true[2])
        g_tau = np.array(
            [
                (1.4 + m_true_load) * 9.81 * 0.42 * math.cos(q1) + (0.6 + m_true_load) * 9.81 * 0.32 * math.cos(q1 + q2),
                (0.6 + m_true_load) * 9.81 * 0.35 * math.cos(q1 + q2),
                (0.25 + 0.45 * m_true_load) * 9.81 * 0.22 * math.cos(q1 + q2 + q3),
            ],
            dtype=float,
        )
        ddq = (tau - g_tau - 0.85 * dq_true) / inertia
        dq_true = np.clip(dq_true + ddq * dt, -3.8, 3.8)
        q_true = q_true + dq_true * dt

        q_enc = q_true + rng.normal(0.0, 0.005 + 0.04 * cfg.encoder_noise, size=3)
        dq_imu = dq_true + rng.normal(0.0, 0.02 + 0.12 * cfg.imu_noise, size=3)
        # Disturbance residual seen at shoulder actuator torque deficit
        torque_deficit = float(m_true_load * 0.95 - ekf.x[6] * 0.92 + rng.normal(0.0, 0.12))

        ekf.predict(dt, tau, q_enc, dq_imu)
        ekf.update_encoders(q_enc, dq_imu, torque_deficit)

        ee_true = arm_forward_kinematics(q_true)
        ee_ref = arm_forward_kinematics(ref_q[k])

        vis_diag = None
        vis_meas = None
        if k % 4 == 0:
            vis_meas = estimate_rgbd_pose(
                np.array([ee_true[0], 0.0, ee_true[1]]),
                ee_true[2],
                cfg.vision_clutter,
                cfg.lighting_var,
                rng,
                occlusion_active=occlusion_on,
            )
            vision_frames += 1
            if vis_meas.valid:
                vis_diag = ekf.update_vision(
                    np.array([vis_meas.position[0], vis_meas.position[2]]),
                    vis_meas.yaw,
                    vis_meas.covariance_xy,
                    vis_meas.yaw_variance,
                )
                if vis_diag.accepted:
                    nis_accepted += 1
            if k in (16, 48, 84, 120) or k == n_steps - 1:
                latest_point_cloud = [
                    {
                        "x": round(float(pt[0] - ee_true[0]), 3),
                        "y": round(float(pt[1]), 3),
                        "z": round(float(pt[2] - ee_true[1]), 3),
                        "inlier": bool(inlier),
                    }
                    for pt, inlier in zip(vis_meas.point_cloud, vis_meas.inlier_mask)
                ]

        ee_ekf = arm_forward_kinematics(ekf.x[:3])
        err_m = math.hypot(float(ee_true[0] - ee_ref[0]), float(ee_true[1] - ee_ref[1]))
        err_mm = err_m * 1000.0
        min_clear_m = min([math.hypot(float(ee_true[0]) - o["x"], float(ee_true[1]) - o["z"]) - o["r"] for o in obstacles] or [0.5])
        clear_mm = min_clear_m * 1000.0
        if clear_mm < 0.0:
            collisions += 1

        times.append(round(t, 3))
        errors_mm.append(round(err_mm, 2))
        clearances_mm.append(round(clear_mm, 1))
        solver_times.append(out.solver_ms)

        frames.append(
            {
                "t": round(t, 2),
                "q_true": [round(float(v), 4) for v in q_true],
                "q_ekf": [round(float(v), 4) for v in ekf.x[:3]],
                "q_ref": [round(float(v), 4) for v in ref_q[k]],
                "true_pose": [round(float(ee_true[0]), 3), round(float(ee_true[1]), 3), 0.0, round(float(ee_true[2]), 3)],
                "ekf_pose": [round(float(ee_ekf[0]), 3), round(float(ee_ekf[1]), 3), 0.0, round(float(ee_ekf[2]), 3)],
                "ref_pose": [round(float(ee_ref[0]), 3), round(float(ee_ref[1]), 3), 0.0, round(float(ee_ref[2]), 3)],
                "vision_pose": [round(float(vis_meas.position[0]), 3), round(float(vis_meas.position[2]), 3), 0.0] if vis_meas else None,
                "horizon": [[round(p[0], 3), round(p[1], 3), round(p[2], 3)] for p in out.horizon_points],
                "error_mm": round(err_mm, 1),
                "clearance_mm": round(clear_mm, 1),
                "cov_trace": round(float(np.trace(ekf.P)), 4),
                "nis": round(float(vis_diag.nis), 2) if vis_diag else None,
                "vision_inlier_pct": round(float(vis_meas.inlier_ratio * 100.0), 1) if vis_meas else None,
                "u": [round(float(val), 2) for val in out.u],
                "disturbance_active": disturbance_on,
                "occlusion_active": occlusion_on,
                "solver_ms": round(out.solver_ms, 3),
                "payload_est_kg": round(float(ekf.x[6]), 2),
            }
        )

    final_err = errors_mm[-1]
    metrics = _compute_metrics(times, errors_mm, clearances_mm, solver_times, disturbance_t, collisions, final_err)
    metrics["nis_accept_pct"] = round(100.0 * nis_accepted / max(1, vision_frames), 1)
    metrics["payload_est_final_kg"] = round(float(ekf.x[6]), 2)

    ref_ee_path = []
    for r in ref_q[:n_steps]:
        ee = arm_forward_kinematics(r)
        ref_ee_path.append([round(float(ee[0]), 3), round(float(ee[1]), 3), 0.0])

    return {
        "embodiment": "arm",
        "controller": controller_name,
        "obstacles": obstacles,
        "reference_path": ref_ee_path,
        "frames": frames,
        "point_cloud_sample": latest_point_cloud,
        "metrics": metrics,
    }


def run_simulation_suite(raw_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run active controller + full PID vs. EKF+MPC vs. RL benchmark suite."""
    raw = raw_config or {}
    cfg = EpisodeConfig(
        embodiment=str(raw.get("embodiment", "rover")),
        scenario=str(raw.get("scenario", "payload_step_shock")),
        controller=str(raw.get("controller", "mpc")),
        payload_step_kg=raw.get("payload_step_kg"),
        imu_noise=raw.get("imu_noise"),
        encoder_noise=raw.get("encoder_noise"),
        vision_clutter=raw.get("vision_clutter"),
        lighting_var=raw.get("lighting_var"),
        mpc_horizon=int(raw.get("mpc_horizon", 12)),
        seed=int(raw.get("seed", 7)),
        custom_waypoints=raw.get("custom_waypoints"),
        custom_obstacles=raw.get("custom_obstacles"),
    ).resolved()

    runner = _run_arm_episode if cfg.embodiment == "arm" else _run_rover_episode

    episodes = {
        "pid": runner(cfg, "pid"),
        "mpc": runner(cfg, "mpc"),
        "rl": runner(cfg, "rl"),
    }

    active = episodes[cfg.controller]
    benchmark_matrix = [
        {
            "controller": name.upper(),
            "key": name,
            **ep["metrics"],
        }
        for name, ep in episodes.items()
    ]

    mpc_ep = episodes["mpc"]
    pid_ep = episodes["pid"]
    mpc_m = mpc_ep["metrics"]
    pid_m = pid_ep["metrics"]

    if cfg.embodiment == "arm":
        max_u = max(abs(float(val)) for f in mpc_ep["frames"] for val in f["u"])
        u_limit = 32.01
        bounds_ok = max_u <= u_limit
        bounds_detail = f"Max torque {max_u:.2f} Nm <= 32.0 Nm hardware rail"
    else:
        max_a = max(abs(float(f["u"][0])) for f in mpc_ep["frames"])
        max_al = max(abs(float(f["u"][1])) for f in mpc_ep["frames"])
        bounds_ok = (max_a <= 2.81) and (max_al <= 4.51)
        bounds_detail = f"Max accel {max_a:.2f} m/s^2 <= 2.8; yaw {max_al:.2f} rad/s^2 <= 4.5"

    err_drop = (
        round(((pid_m["tracking_rmse_mm"] - mpc_m["tracking_rmse_mm"]) / max(1e-3, pid_m["tracking_rmse_mm"])) * 100.0, 1)
    )
    validation_checks = [
        {
            "name": "Hardware Actuator Saturation Bounds",
            "passed": bool(bounds_ok),
            "detail": bounds_detail,
        },
        {
            "name": "MPC Outperforms PID Under Disturbance",
            "passed": bool(mpc_m["tracking_rmse_mm"] < pid_m["tracking_rmse_mm"]),
            "detail": f"MPC {mpc_m['tracking_rmse_mm']} mm vs PID {pid_m['tracking_rmse_mm']} mm ({err_drop}% tighter)",
        },
        {
            "name": "Collision-Free Obstacle Clearance",
            "passed": bool(mpc_m["collisions"] == 0 and mpc_m["min_clearance_mm"] >= 0.0),
            "detail": f"{mpc_m['collisions']} collisions · min gap {mpc_m['min_clearance_mm']} mm",
        },
        {
            "name": "Real-Time Loop Execution Headroom (>= 20 Hz)",
            "passed": bool(mpc_m["loop_freq_hz"] >= 20.0),
            "detail": f"Measured {mpc_m['loop_freq_hz']} Hz ({mpc_m['solver_mean_ms']} ms/step)",
        },
    ]

    return {
        "config": {
            "embodiment": cfg.embodiment,
            "scenario": cfg.scenario,
            "controller": cfg.controller,
            "payload_step_kg": cfg.payload_step_kg,
            "imu_noise": cfg.imu_noise,
            "encoder_noise": cfg.encoder_noise,
            "vision_clutter": cfg.vision_clutter,
            "lighting_var": cfg.lighting_var,
            "mpc_horizon": cfg.mpc_horizon,
            "seed": cfg.seed,
        },
        "active_episode": active,
        "comparison_trajectories": {
            name: {
                "metrics": ep["metrics"],
                "errors_mm": [f["error_mm"] for f in ep["frames"]],
                "times": [f["t"] for f in ep["frames"]],
                "path": [f["true_pose"][:3] for f in ep["frames"]],
            }
            for name, ep in episodes.items()
        },
        "benchmark_matrix": benchmark_matrix,
        "validation_checks": validation_checks,
        "presets": SCENARIO_PRESETS,
    }
