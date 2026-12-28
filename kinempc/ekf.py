"""Multi-Rate Extended Kalman Filter (EKF) for Rover & 3-DOF Manipulator.

Fuses noisy high-rate encoders + IMU streams in the prediction step with
asynchronous low-rate RGB-D vision pose updates via linearized Jacobians,
Joseph-form covariance updates, and Normalized Innovation Squared (NIS) gating.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass
class EKFUpdateDiagnostics:
    nis: float
    accepted: bool
    vision_used: bool
    cov_trace: float
    gyro_bias_est: float
    payload_est_kg: float


class RoverEKF:
    """6-state Rover EKF: [px, py, theta, v, omega, b_gyro]."""

    def __init__(self, initial_state: np.ndarray | None = None, imu_noise: float = 0.04, encoder_noise: float = 0.03) -> None:
        self.x = (
            np.array(initial_state, dtype=float).copy()
            if initial_state is not None
            else np.zeros(6, dtype=float)
        )
        self.P = np.diag([0.02, 0.02, 0.015, 0.05, 0.05, 0.02])
        self.imu_noise = float(imu_noise)
        self.encoder_noise = float(encoder_noise)

    def predict(self, dt: float, u_cmd: np.ndarray, v_enc: float, w_imu: float) -> None:
        """Propagate state via unicycle kinematics + wheel/IMU sensor blending."""
        px, py, th, v, w, b_g = self.x
        a_cmd, alpha_cmd = float(u_cmd[0]), float(u_cmd[1])

        # Blend commanded kinematics with encoder velocity and bias-corrected IMU yaw rate
        v_pred = 0.55 * (v + a_cmd * dt) + 0.45 * v_enc
        w_imu_corr = w_imu - b_g
        w_pred = 0.45 * (w + alpha_cmd * dt) + 0.55 * w_imu_corr

        th_mid = th + 0.5 * w_pred * dt
        px_next = px + v_pred * math.cos(th_mid) * dt
        py_next = py + v_pred * math.sin(th_mid) * dt
        th_next = wrap_angle(th + w_pred * dt)

        self.x = np.array([px_next, py_next, th_next, v_pred, w_pred, b_g], dtype=float)

        # Analytic state-transition Jacobian F
        F = np.eye(6, dtype=float)
        F[0, 2] = -v_pred * math.sin(th_mid) * dt
        F[0, 3] = math.cos(th_mid) * dt
        F[1, 2] = v_pred * math.cos(th_mid) * dt
        F[1, 3] = math.sin(th_mid) * dt
        F[2, 4] = dt
        F[2, 5] = -0.55 * dt

        q_pos = (0.012 + 0.14 * self.encoder_noise) * dt
        q_vel = (0.045 + 0.35 * self.encoder_noise) * dt
        q_rot = (0.010 + 0.18 * self.imu_noise) * dt
        q_bias = 0.0025 * dt
        Q = np.diag([q_pos, q_pos, q_rot, q_vel, q_rot * 1.4, q_bias])
        self.P = F @ self.P @ F.T + Q

    def update_encoders_imu(self, v_enc: float, w_imu: float) -> None:
        """High-rate proprioceptive measurement update on velocity & bias-corrected yaw rate."""
        H = np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            ],
            dtype=float,
        )
        z = np.array([v_enc, w_imu], dtype=float)
        R = np.diag([(0.025 + 0.30 * self.encoder_noise) ** 2, (0.02 + 0.35 * self.imu_noise) ** 2])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def update_vision(
        self,
        pos_xy: np.ndarray,
        yaw_vis: float,
        cov_xy: np.ndarray,
        yaw_var: float,
    ) -> EKFUpdateDiagnostics:
        """Low-rate RGB-D global pose correction with Chi-square NIS outlier gate."""
        H = np.zeros((3, 6), dtype=float)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        H[2, 2] = 1.0

        z = np.array([pos_xy[0], pos_xy[1], yaw_vis], dtype=float)
        y = z - self.x[:3]
        y[2] = wrap_angle(y[2])

        R = np.zeros((3, 3), dtype=float)
        R[:2, :2] = cov_xy
        R[2, 2] = yaw_var

        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)

        # Chi-square 3-DOF 99% gate (~11.34); reject gross clutter spikes
        accepted = nis <= 12.5
        if accepted:
            K = self.P @ H.T @ S_inv
            self.x = self.x + K @ y
            self.x[2] = wrap_angle(self.x[2])
            I_KH = np.eye(6) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        return EKFUpdateDiagnostics(
            nis=nis,
            accepted=accepted,
            vision_used=True,
            cov_trace=float(np.trace(self.P)),
            gyro_bias_est=float(self.x[5]),
            payload_est_kg=0.0,
        )


def arm_forward_kinematics(q: np.ndarray, lengths: tuple[float, float, float] = (0.72, 0.58, 0.36)) -> np.ndarray:
    """Planar vertical 3-DOF manipulator forward kinematics: returns [x, z_height, phi]."""
    l1, l2, l3 = lengths
    q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
    a1 = q1
    a2 = q1 + q2
    a3 = q1 + q2 + q3
    x = l1 * math.cos(a1) + l2 * math.cos(a2) + l3 * math.cos(a3)
    z = 0.28 + l1 * math.sin(a1) + l2 * math.sin(a2) + l3 * math.sin(a3)
    return np.array([x, z, wrap_angle(a3)], dtype=float)


def arm_jacobian(q: np.ndarray, lengths: tuple[float, float, float] = (0.72, 0.58, 0.36)) -> np.ndarray:
    """Analytic 3x3 Jacobian d[x, z, phi]/dq for 3-DOF manipulator."""
    l1, l2, l3 = lengths
    q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
    a1 = q1
    a2 = q1 + q2
    a3 = q1 + q2 + q3

    s1, c1 = math.sin(a1), math.cos(a1)
    s2, c2 = math.sin(a2), math.cos(a2)
    s3, c3 = math.sin(a3), math.cos(a3)

    return np.array(
        [
            [-l1 * s1 - l2 * s2 - l3 * s3, -l2 * s2 - l3 * s3, -l3 * s3],
            [l1 * c1 + l2 * c2 + l3 * c3, l2 * c2 + l3 * c3, l3 * c3],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )


class ArmEKF:
    """7-state 3-DOF Manipulator EKF: [q1, q2, q3, dq1, dq2, dq3, m_payload_est]."""

    def __init__(
        self,
        initial_q: np.ndarray | None = None,
        imu_noise: float = 0.04,
        encoder_noise: float = 0.03,
        lengths: tuple[float, float, float] = (0.72, 0.58, 0.36),
    ) -> None:
        q0 = np.array(initial_q if initial_q is not None else [0.85, -0.75, 0.15], dtype=float)
        self.x = np.array([q0[0], q0[1], q0[2], 0.0, 0.0, 0.0, 0.0], dtype=float)
        self.P = np.diag([0.015, 0.015, 0.015, 0.04, 0.04, 0.04, 0.25])
        self.imu_noise = float(imu_noise)
        self.encoder_noise = float(encoder_noise)
        self.lengths = lengths

    def predict(self, dt: float, tau_cmd: np.ndarray, q_enc: np.ndarray, dq_imu: np.ndarray) -> None:
        """Predict joint state + disturbance observer effect from torque & sensor streams."""
        q = self.x[:3]
        dq = self.x[3:6]
        m_load = max(0.0, float(self.x[6]))

        # Simplified decoupled effective inertia & gravity torque under estimated payload
        l1, l2, l3 = self.lengths
        q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
        inertia = np.array([1.25 + 0.55 * m_load, 0.72 + 0.30 * m_load, 0.28 + 0.12 * m_load], dtype=float)
        g_const = 9.81
        g_torque = np.array(
            [
                (1.4 + m_load) * g_const * 0.42 * math.cos(q1) + (0.6 + m_load) * g_const * 0.32 * math.cos(q1 + q2),
                (0.6 + m_load) * g_const * 0.35 * math.cos(q1 + q2),
                (0.25 + 0.45 * m_load) * g_const * 0.22 * math.cos(q1 + q2 + q3),
            ],
            dtype=float,
        )
        ddq = (tau_cmd - g_torque - 0.85 * dq) / inertia

        dq_next = 0.55 * (dq + ddq * dt) + 0.45 * dq_imu
        q_next = 0.65 * (q + dq_next * dt) + 0.35 * q_enc

        self.x[:3] = q_next
        self.x[3:6] = dq_next
        self.x[6] = m_load

        F = np.eye(7, dtype=float)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        F[3:6, 6] = -g_const * 0.38 * dt / inertia

        Q = np.diag(
            [
                (0.004 + 0.04 * self.encoder_noise) * dt,
                (0.004 + 0.04 * self.encoder_noise) * dt,
                (0.004 + 0.04 * self.encoder_noise) * dt,
                (0.03 + 0.16 * self.imu_noise) * dt,
                (0.03 + 0.16 * self.imu_noise) * dt,
                (0.03 + 0.16 * self.imu_noise) * dt,
                0.28 * dt,  # allows online payload mass adaptation
            ]
        )
        self.P = F @ self.P @ F.T + Q

    def update_encoders(self, q_enc: np.ndarray, dq_imu: np.ndarray, ee_accel_residual: float) -> None:
        """Fuse joint encoders + IMU velocity and feed vertical torque residual into payload state."""
        H = np.zeros((6, 7), dtype=float)
        H[:6, :6] = np.eye(6)
        z = np.concatenate([q_enc, dq_imu])
        r_q = (0.008 + 0.06 * self.encoder_noise) ** 2
        r_dq = (0.025 + 0.18 * self.imu_noise) ** 2
        R = np.diag([r_q, r_q, r_q, r_dq, r_dq, r_dq])

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y

        # Direct low-pass disturbance observer signal for payload estimation
        payload_obs = float(np.clip(self.x[6] + 0.16 * ee_accel_residual, 0.0, 5.0))
        self.x[6] = payload_obs

        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def update_vision(self, ee_pos_xz: np.ndarray, ee_phi: float, cov_xy: np.ndarray, yaw_var: float) -> EKFUpdateDiagnostics:
        """Fuse low-rate RGB-D end-effector pose via analytic FK Jacobian."""
        q = self.x[:3]
        fk = arm_forward_kinematics(q, self.lengths)
        J = arm_jacobian(q, self.lengths)

        H = np.zeros((3, 7), dtype=float)
        H[:, :3] = J

        z = np.array([ee_pos_xz[0], ee_pos_xz[1], ee_phi], dtype=float)
        y = z - fk
        y[2] = wrap_angle(y[2])

        R = np.zeros((3, 3), dtype=float)
        R[:2, :2] = cov_xy
        R[2, 2] = yaw_var

        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)
        accepted = nis <= 13.5

        if accepted:
            K = self.P @ H.T @ S_inv
            self.x = self.x + K @ y
            self.x[6] = float(np.clip(self.x[6], 0.0, 5.0))
            I_KH = np.eye(7) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        return EKFUpdateDiagnostics(
            nis=nis,
            accepted=accepted,
            vision_used=True,
            cov_trace=float(np.trace(self.P)),
            gyro_bias_est=0.0,
            payload_est_kg=float(self.x[6]),
        )
