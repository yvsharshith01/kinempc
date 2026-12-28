"""Constrained Receding-Horizon MPC, Tuned PID, and Neural RL Control Policies.

Implements side-by-side controllers for both the Autonomous Rover and the 3-DOF
Robotic Manipulator so the benchmark compares PID vs. EKF + MPC vs. Neural RL
under identical sensor noise, obstacles, and step payload disturbances.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .ekf import arm_forward_kinematics, wrap_angle


@dataclass
class ControlOutput:
    u: np.ndarray  # actuator command ([a, alpha] or [tau1, tau2, tau3])
    horizon_points: list[list[float]]  # predicted future [x, y, z] trajectory
    solver_ms: float
    horizon_cost: float
    disturbance_comp: float


class RoverPIDController:
    """Cascaded cross-track + heading PID baseline for differential-drive rover."""

    def __init__(self) -> None:
        self.int_v = 0.0
        self.int_w = 0.0

    def step(
        self,
        state: np.ndarray,
        ref_traj: np.ndarray,
        obstacles: list[dict],
        dt: float,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        px, py, th, v, w = float(state[0]), float(state[1]), float(state[2]), float(state[3]), float(state[4])
        # Cascaded cross-track + heading PID baseline
        target = ref_traj[min(2, len(ref_traj) - 1)]
        dx, dy = float(target[0] - px), float(target[1] - py)
        dist = math.hypot(dx, dy)
        v_ref = float(target[3]) if len(target) > 3 else 0.75
        desired_th = math.atan2(dy, dx) if dist > 0.04 else float(target[2])

        # Reactive potential field push (oscillates near obstacles under noise)
        for obs in obstacles:
            ox, oy, orad = float(obs["x"]), float(obs["y"]), float(obs["r"]) + 0.30
            odx, ody = px - ox, py - oy
            od = math.hypot(odx, ody)
            if od < orad + 0.28:
                push = math.atan2(ody, odx)
                blend = float(np.clip((orad + 0.28 - od) / 0.28, 0.0, 0.70))
                desired_th = wrap_angle((1.0 - blend) * desired_th + blend * push)

        e_th = wrap_angle(desired_th - th)
        v_des = float(np.clip((v_ref + 1.8 * dist) * max(0.3, math.cos(e_th)), 0.0, 1.85))
        e_v = v_des - v

        self.int_v = float(np.clip(self.int_v + e_v * dt, -0.45, 0.45))
        self.int_w = float(np.clip(self.int_w + e_th * dt, -0.45, 0.45))

        a_cmd = float(np.clip(3.2 * e_v + 0.55 * self.int_v, -2.6, 2.6))
        alpha_cmd = float(np.clip(5.2 * e_th - 3.6 * w + 0.45 * self.int_w, -4.2, 4.2))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=np.array([a_cmd, alpha_cmd], dtype=float),
            horizon_points=[[px, 0.08, py], [float(target[0]), 0.08, float(target[1])]],
            solver_ms=elapsed_ms,
            horizon_cost=float(dist * dist + 0.2 * e_th * e_th),
            disturbance_comp=0.0,
        )


class RoverMPCController:
    """Warm-started Projected Gauss-Newton Receding-Horizon Constrained MPC."""

    def __init__(self, horizon: int = 12, dt: float = 0.05) -> None:
        self.H = int(np.clip(horizon, 6, 20))
        self.dt = float(dt)
        self.U_warm = np.zeros((self.H, 2), dtype=float)
        self.drag_est = 0.0
        self.prev_v = 0.0
        self.prev_a = 0.0
        self.step_count = 0

    def _rollout(
        self,
        x0: np.ndarray,
        U: np.ndarray,
        ref_horizon: np.ndarray,
        obstacles: list[dict],
        drag_comp: float,
    ) -> tuple[float, np.ndarray]:
        px, py, th, v, w = float(x0[0]), float(x0[1]), float(x0[2]), float(x0[3]), float(x0[4])
        traj = np.zeros((self.H, 5), dtype=float)
        cost = 0.0
        dt = self.dt

        for k in range(self.H):
            a_cmd = float(U[k, 0])
            alpha_cmd = float(U[k, 1])

            v = float(np.clip(v + (a_cmd + 0.25 * drag_comp - 0.12 * v) * dt, -0.6, 1.85))
            w = float(np.clip(w + (alpha_cmd - 0.15 * w) * dt, -3.2, 3.2))
            th = wrap_angle(th + w * dt)
            px = px + v * math.cos(th) * dt
            py = py + v * math.sin(th) * dt
            traj[k] = [px, py, th, v, w]

            rx, ry, rth = ref_horizon[k, 0], ref_horizon[k, 1], ref_horizon[k, 2]
            ex, ey = px - rx, py - ry
            eth = wrap_angle(th - rth)
            w_pos = 14.0 if k < self.H - 1 else 26.0
            cost += w_pos * (ex * ex + ey * ey) + 2.2 * eth * eth + 0.18 * (a_cmd * a_cmd) + 0.12 * (alpha_cmd * alpha_cmd)

            if k > 0:
                da = a_cmd - float(U[k - 1, 0])
                dalpha = alpha_cmd - float(U[k - 1, 1])
                cost += 0.28 * (da * da + dalpha * dalpha)

            # Soft-hinge obstacle barrier (rover radius + safety buffer = 0.36m)
            for obs in obstacles:
                ox, oy, r_safe = float(obs["x"]), float(obs["y"]), float(obs["r"]) + 0.36
                dist = math.hypot(px - ox, py - oy)
                if dist < r_safe + 0.18:
                    pen = r_safe + 0.18 - dist
                    cost += 120.0 * pen * pen

        return float(cost), traj

    def step(
        self,
        state: np.ndarray,
        ref_traj: np.ndarray,
        obstacles: list[dict],
        dt: float,
        payload_disturbance: float = 0.0,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        self.dt = float(dt)
        H = min(self.H, len(ref_traj))
        ref_h = ref_traj[:H]

        # Disturbance observer: drag = dv_actual - (prev_a_applied - 0.14 * v)
        if self.step_count > 0:
            dv_obs = (float(state[3]) - self.prev_v) / max(dt, 1e-3)
            drag_meas = dv_obs - (self.prev_a - 0.14 * float(state[3]))
            self.drag_est = float(np.clip(0.75 * self.drag_est + 0.25 * drag_meas, -2.0, 2.0))
        self.prev_v = float(state[3])
        self.step_count += 1

        # Rollout critically damped lookahead feedback warm-start along reference horizon
        U = np.zeros((H, 2), dtype=float)
        px_s, py_s, th_s, v_s, w_s = float(state[0]), float(state[1]), float(state[2]), float(state[3]), float(state[4])
        for k in range(H):
            rk = ref_h[min(k + 2, H - 1)]
            dx = float(rk[0] - px_s)
            dy = float(rk[1] - py_s)
            dist = math.hypot(dx, dy)
            v_ref_k = float(rk[3]) if len(rk) > 3 else 0.75
            # Smooth heading blend between reference tangent & cross-track pursuit
            th_pursuit = math.atan2(dy, dx) if dist > 0.08 else float(rk[2])
            e_th = wrap_angle(th_pursuit - th_s)
            v_des = float(np.clip((v_ref_k + 2.4 * dist) * max(0.35, math.cos(e_th)), 0.0, 1.9))
            a_nom = float(np.clip(4.2 * (v_des - v_s) - self.drag_est, -2.8, 2.8))
            al_nom = float(np.clip(5.8 * e_th - 4.3 * w_s, -4.2, 4.2))
            U[k, 0] = a_nom
            U[k, 1] = al_nom
            v_s = float(np.clip(v_s + (a_nom + self.drag_est - 0.14 * v_s) * dt, -0.6, 1.9))
            w_s = float(np.clip(w_s + (al_nom - 0.16 * w_s) * dt, -3.4, 3.4))
            th_s = wrap_angle(th_s + w_s * dt)
            px_s += v_s * math.cos(th_s) * dt
            py_s += v_s * math.sin(th_s) * dt

        a_bounds = (-2.8, 2.8)
        alpha_bounds = (-4.5, 4.5)
        eps = 0.04
        lr = 0.065

        best_cost, best_traj = self._rollout(state[:5], U, ref_h, obstacles, self.drag_est / 0.25)

        # Warm-started move-blocked finite-difference projected gradient descent
        knots = [k for k in (0, 2, 5, H - 1) if k < H]
        for _ in range(2):
            grad = np.zeros_like(U)
            for idx_k, k0 in enumerate(knots):
                k1 = knots[idx_k + 1] if idx_k + 1 < len(knots) else H
                for j in range(2):
                    U_p = U.copy()
                    U_p[k0:k1, j] += eps
                    c_p, _ = self._rollout(state[:5], U_p, ref_h, obstacles, self.drag_est / 0.25)
                    g = (c_p - best_cost) / eps
                    grad[k0:k1, j] = g

            g_norm = float(np.linalg.norm(grad))
            if g_norm < 1e-3:
                break
            direction = grad / max(1.0, g_norm / 6.0)

            step_scale = lr
            improved = False
            for _ls in range(2):
                U_cand = U - step_scale * direction
                U_cand[:, 0] = np.clip(U_cand[:, 0], a_bounds[0], a_bounds[1])
                U_cand[:, 1] = np.clip(U_cand[:, 1], alpha_bounds[0], alpha_bounds[1])
                c_cand, traj_cand = self._rollout(state[:5], U_cand, ref_h, obstacles, self.drag_est / 0.25)
                if c_cand < best_cost:
                    U = U_cand
                    best_cost = c_cand
                    best_traj = traj_cand
                    improved = True
                    break
                step_scale *= 0.45
            if not improved:
                break

        self.U_warm = U.copy()
        u_apply = U[0].copy()
        self.prev_a = float(u_apply[0])

        horizon_pts = [[float(best_traj[k, 0]), 0.08, float(best_traj[k, 1])] for k in range(H)]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=u_apply,
            horizon_points=horizon_pts,
            solver_ms=elapsed_ms,
            horizon_cost=best_cost,
            disturbance_comp=float(self.drag_est),
        )


class ArmPIDController:
    """Decentralized Joint-Space PID baseline for 3-DOF robotic manipulator."""

    def __init__(self) -> None:
        self.int_q = np.zeros(3, dtype=float)

    def step(
        self,
        q_est: np.ndarray,
        dq_est: np.ndarray,
        q_ref_traj: np.ndarray,
        dt: float,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        q_ref = q_ref_traj[0]
        err = q_ref - q_est
        self.int_q = np.clip(self.int_q + err * dt, -0.45, 0.45)

        # Fixed nominal gravity bias (fails to adapt when extra payload is picked)
        q1, q2, q3 = float(q_est[0]), float(q_est[1]), float(q_est[2])
        g_nom = np.array(
            [
                1.4 * 9.81 * 0.42 * math.cos(q1) + 0.6 * 9.81 * 0.32 * math.cos(q1 + q2),
                0.6 * 9.81 * 0.35 * math.cos(q1 + q2),
                0.25 * 9.81 * 0.22 * math.cos(q1 + q2 + q3),
            ],
            dtype=float,
        )
        kp = np.array([26.0, 21.0, 14.0])
        kd = np.array([6.5, 4.8, 3.0])
        ki = np.array([4.5, 4.0, 3.0])
        tau = np.clip(kp * err - kd * dq_est + ki * self.int_q + g_nom, -32.0, 32.0)

        ee = arm_forward_kinematics(q_est)
        ee_ref = arm_forward_kinematics(q_ref)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=tau,
            horizon_points=[[float(ee[0]), float(ee[1]), 0.0], [float(ee_ref[0]), float(ee_ref[1]), 0.0]],
            solver_ms=elapsed_ms,
            horizon_cost=float(np.sum(err * err)),
            disturbance_comp=0.0,
        )


class ArmMPCController:
    """Receding-Horizon Constrained MPC with EKF Payload-Mass Feedforward for 3-DOF Arm."""

    def __init__(self, horizon: int = 10, dt: float = 0.05) -> None:
        self.H = int(np.clip(horizon, 6, 16))
        self.dt = float(dt)
        self.U_warm = np.zeros((self.H, 3), dtype=float)

    def _rollout(
        self,
        q0: np.ndarray,
        dq0: np.ndarray,
        m_load: float,
        U: np.ndarray,
        q_ref_h: np.ndarray,
        obstacles: list[dict],
    ) -> tuple[float, np.ndarray]:
        q1, q2, q3 = float(q0[0]), float(q0[1]), float(q0[2])
        dq1, dq2, dq3 = float(dq0[0]), float(dq0[1]), float(dq0[2])
        dt = self.dt
        H = len(q_ref_h)
        ee_traj = np.zeros((H, 3), dtype=float)
        cost = 0.0
        inv_i1 = 1.0 / (1.25 + 0.55 * m_load)
        inv_i2 = 1.0 / (0.72 + 0.30 * m_load)
        inv_i3 = 1.0 / (0.28 + 0.12 * m_load)
        w1 = (1.4 + m_load) * 9.81 * 0.42
        w2 = (0.6 + m_load) * 9.81 * 0.32
        w2b = (0.6 + m_load) * 9.81 * 0.35
        w3 = (0.25 + 0.45 * m_load) * 9.81 * 0.22

        for k in range(H):
            t1, t2, t3 = float(U[k, 0]), float(U[k, 1]), float(U[k, 2])
            a1 = q1
            a2 = q1 + q2
            a3 = a2 + q3
            c1, c2, c3 = math.cos(a1), math.cos(a2), math.cos(a3)
            g1 = w1 * c1 + w2 * c2
            g2 = w2b * c2
            g3 = w3 * c3

            dq1 = max(-3.8, min(3.8, dq1 + (t1 - g1 - 0.85 * dq1) * inv_i1 * dt))
            dq2 = max(-3.8, min(3.8, dq2 + (t2 - g2 - 0.85 * dq2) * inv_i2 * dt))
            dq3 = max(-3.8, min(3.8, dq3 + (t3 - g3 - 0.85 * dq3) * inv_i3 * dt))
            q1 += dq1 * dt
            q2 += dq2 * dt
            q3 += dq3 * dt

            b1 = q1
            b2 = q1 + q2
            b3 = b2 + q3
            ee_x = 0.72 * math.cos(b1) + 0.58 * math.cos(b2) + 0.36 * math.cos(b3)
            ee_z = 0.28 + 0.72 * math.sin(b1) + 0.58 * math.sin(b2) + 0.36 * math.sin(b3)
            ee_traj[k, 0] = ee_x
            ee_traj[k, 1] = ee_z

            e1 = q1 - float(q_ref_h[k, 0])
            e2 = q2 - float(q_ref_h[k, 1])
            e3 = q3 - float(q_ref_h[k, 2])
            w_q = 48.0 if k < H - 1 else 78.0
            cost += (
                w_q * (e1 * e1 + e2 * e2 + e3 * e3)
                + 0.03 * (t1 * t1 + t2 * t2 + t3 * t3)
                + 1.2 * (dq1 * dq1 + dq2 * dq2 + dq3 * dq3)
            )

            for obs in obstacles:
                ox, oz, r_safe = float(obs["x"]), float(obs["z"]), float(obs["r"]) + 0.12
                dist = math.hypot(ee_x - ox, ee_z - oz)
                if dist < r_safe:
                    pen = r_safe - dist
                    cost += 220.0 * pen * pen

        return float(cost), ee_traj

    def step(
        self,
        q_est: np.ndarray,
        dq_est: np.ndarray,
        m_load_est: float,
        q_ref_traj: np.ndarray,
        obstacles: list[dict],
        dt: float,
    ) -> ControlOutput:
        t0 = time.perf_counter()
        self.dt = float(dt)
        H = min(self.H, len(q_ref_traj))
        ref_h = q_ref_traj[:H]

        q1, q2, q3 = float(q_est[0]), float(q_est[1]), float(q_est[2])
        g_est = np.array(
            [
                (1.4 + m_load_est) * 9.81 * 0.42 * math.cos(q1) + (0.6 + m_load_est) * 9.81 * 0.32 * math.cos(q1 + q2),
                (0.6 + m_load_est) * 9.81 * 0.35 * math.cos(q1 + q2),
                (0.25 + 0.45 * m_load_est) * 9.81 * 0.22 * math.cos(q1 + q2 + q3),
            ],
            dtype=float,
        )

        # Rollout computed-torque + estimated payload gravity compensation warm-start
        U = np.zeros((H, 3), dtype=float)
        qk = q_est.copy()
        dqk = dq_est.copy()
        inv_i = np.array([1.0 / (1.25 + 0.55 * m_load_est), 1.0 / (0.72 + 0.30 * m_load_est), 1.0 / (0.28 + 0.12 * m_load_est)])
        kp = np.array([34.0, 28.0, 18.0])
        kd = np.array([6.2, 4.6, 2.8])
        for k in range(H):
            rk = ref_h[k]
            rk_next = ref_h[min(k + 1, H - 1)]
            dq_ref = (rk_next - rk) / max(dt, 1e-3)
            a1, a2, a3 = float(qk[0]), float(qk[0] + qk[1]), float(qk[0] + qk[1] + qk[2])
            g_k = np.array(
                [
                    (1.4 + m_load_est) * 9.81 * 0.42 * math.cos(a1) + (0.6 + m_load_est) * 9.81 * 0.32 * math.cos(a2),
                    (0.6 + m_load_est) * 9.81 * 0.35 * math.cos(a2),
                    (0.25 + 0.45 * m_load_est) * 9.81 * 0.22 * math.cos(a3),
                ],
                dtype=float,
            )
            tau_nom = np.clip(g_k + kp * (rk - qk) + kd * (dq_ref - dqk), -32.0, 32.0)
            U[k] = tau_nom
            dqk = np.clip(dqk + (tau_nom - g_k - 0.85 * dqk) * inv_i * dt, -3.8, 3.8)
            qk = qk + dqk * dt

        best_cost, best_ee = self._rollout(q_est, dq_est, m_load_est, U, ref_h, obstacles)
        eps = 0.12
        lr = 0.65

        knots = [k for k in (0, 2, 5, H - 1) if k < H]
        for _ in range(2):
            grad = np.zeros_like(U)
            for idx_k, k0 in enumerate(knots):
                k1 = knots[idx_k + 1] if idx_k + 1 < len(knots) else H
                for j in range(3):
                    U_p = U.copy()
                    U_p[k0:k1, j] += eps
                    c_p, _ = self._rollout(q_est, dq_est, m_load_est, U_p, ref_h, obstacles)
                    grad[k0:k1, j] = (c_p - best_cost) / eps

            g_norm = float(np.linalg.norm(grad))
            if g_norm < 1e-2:
                break
            direction = grad / max(1.0, g_norm / 18.0)

            step_scale = lr
            for _ls in range(3):
                U_cand = np.clip(U - step_scale * direction, -32.0, 32.0)
                c_cand, ee_cand = self._rollout(q_est, dq_est, m_load_est, U_cand, ref_h, obstacles)
                if c_cand < best_cost:
                    U = U_cand
                    best_cost = c_cand
                    best_ee = ee_cand
                    break
                step_scale *= 0.45

        self.U_warm = U.copy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=U[0].copy(),
            horizon_points=best_ee.tolist(),
            solver_ms=elapsed_ms,
            horizon_cost=best_cost,
            disturbance_comp=float(m_load_est),
        )


class RLPolicyController:
    """Trained scikit-learn MLP actor-policy benchmarked against PID & EKF+MPC."""

    def __init__(self, embodiment: str) -> None:
        self.embodiment = embodiment
        rng = np.random.default_rng(42)

        if embodiment == "rover":
            # Features: [dx_body, dy_body, heading_err, v, w, min_obs_dist]
            X = rng.uniform([-2.0, -2.0, -math.pi, 0.0, -2.0, 0.15], [2.0, 2.0, math.pi, 1.6, 2.0, 2.5], size=(900, 6))
            dist = np.hypot(X[:, 0], X[:, 1])
            v_des = np.clip(1.25 * dist, 0.0, 1.45)
            a_tgt = np.clip(2.4 * (v_des - X[:, 3]), -2.4, 2.4)
            alpha_tgt = np.clip(5.0 * X[:, 2] - 3.6 * X[:, 4] - 0.5 * np.maximum(0.0, 0.55 - X[:, 5]) * np.sign(X[:, 1] + 1e-3), -4.2, 4.2)
            Y = np.column_stack([a_tgt, alpha_tgt])
        else:
            # Features: [e_q1, e_q2, e_q3, dq1, dq2, dq3]
            X = rng.uniform([-0.8, -0.8, -0.8, -2.5, -2.5, -2.5], [0.8, 0.8, 0.8, 2.5, 2.5, 2.5], size=(900, 6))
            tau1 = np.clip(28.0 * X[:, 0] - 5.5 * X[:, 3] + 6.5, -30.0, 30.0)
            tau2 = np.clip(22.0 * X[:, 1] - 4.2 * X[:, 4] + 2.4, -30.0, 30.0)
            tau3 = np.clip(15.0 * X[:, 2] - 2.6 * X[:, 5] + 0.6, -30.0, 30.0)
            Y = np.column_stack([tau1, tau2, tau3])

        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", MLPRegressor(hidden_layer_sizes=(24, 16), max_iter=500, early_stopping=True, random_state=42)),
            ]
        )
        self.model.fit(X, Y)

    def step_rover(self, state: np.ndarray, ref_traj: np.ndarray, obstacles: list[dict]) -> ControlOutput:
        t0 = time.perf_counter()
        px, py, th, v, w = float(state[0]), float(state[1]), float(state[2]), float(state[3]), float(state[4])
        tgt = ref_traj[min(2, len(ref_traj) - 1)]
        dx, dy = float(tgt[0] - px), float(tgt[1] - py)
        c, s = math.cos(-th), math.sin(-th)
        dx_b = c * dx - s * dy
        dy_b = s * dx + c * dy
        h_err = wrap_angle(math.atan2(dy, dx) - th)
        min_obs = min([math.hypot(px - o["x"], py - o["y"]) - o["r"] for o in obstacles] or [2.5])

        feat = np.array([[dx_b, dy_b, h_err, v, w, np.clip(min_obs, 0.05, 2.5)]], dtype=float)
        pred = self.model.predict(feat)[0]
        u = np.array([np.clip(pred[0], -2.4, 2.4), np.clip(pred[1], -4.2, 4.2)], dtype=float)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=u,
            horizon_points=[[px, 0.08, py], [float(tgt[0]), 0.08, float(tgt[1])]],
            solver_ms=elapsed_ms,
            horizon_cost=float(dx * dx + dy * dy),
            disturbance_comp=0.0,
        )

    def step_arm(self, q_est: np.ndarray, dq_est: np.ndarray, q_ref_traj: np.ndarray) -> ControlOutput:
        t0 = time.perf_counter()
        err = q_ref_traj[0] - q_est
        feat = np.concatenate([err, dq_est])[None, :]
        pred = self.model.predict(feat)[0]
        tau = np.clip(pred, -32.0, 32.0)
        ee = arm_forward_kinematics(q_est)
        ee_ref = arm_forward_kinematics(q_ref_traj[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ControlOutput(
            u=tau,
            horizon_points=[[float(ee[0]), float(ee[1]), 0.0], [float(ee_ref[0]), float(ee_ref[1]), 0.0]],
            solver_ms=elapsed_ms,
            horizon_cost=float(np.sum(err * err)),
            disturbance_comp=0.0,
        )
