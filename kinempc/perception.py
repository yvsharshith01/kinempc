"""RGB-D Target Pose Estimation under Clutter & Lighting Variation.

Simulates an asymmetric fiducial marker / payload geometry observed in noisy
RGB-D depth frames with background clutter outliers and lighting dropouts,
then recovers 3D/planar target pose via IRLS-weighted Kabsch SVD registration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


# Asymmetric 8-point 3D fiducial body frame (meters)
MODEL_POINTS_3D = np.array(
    [
        [-0.14, -0.09, 0.00],
        [0.14, -0.09, 0.00],
        [0.16, 0.08, 0.00],
        [-0.12, 0.10, 0.00],
        [-0.08, -0.04, 0.11],
        [0.10, -0.04, 0.11],
        [0.09, 0.06, 0.14],
        [-0.06, 0.06, 0.14],
    ],
    dtype=float,
)


@dataclass
class VisionMeasurement:
    """Estimated pose and uncertainty covariance from a single RGB-D frame."""

    valid: bool
    position: np.ndarray  # [x, y, z] in meters
    yaw: float  # radians
    covariance_xy: np.ndarray  # 2x2 measurement covariance
    yaw_variance: float
    inlier_ratio: float
    confidence: float
    rmse_mm: float
    point_cloud: np.ndarray  # Nx3 observed points (world/sensor snapshot)
    inlier_mask: np.ndarray  # N boolean mask


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _kabsch_weighted(src: np.ndarray, dst: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Kabsch / Procrustes 3D rigid transform R, t aligning src -> dst."""
    w = np.clip(weights, 1e-6, None)
    w_sum = float(np.sum(w))
    w_col = (w / w_sum)[:, None]
    src_mean = np.sum(src * w_col, axis=0)
    dst_mean = np.sum(dst * w_col, axis=0)

    p = src - src_mean
    q = dst - dst_mean
    cov = (p * w_col).T @ q
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    diag = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    rot = vt.T @ diag @ u.T
    trans = dst_mean - rot @ src_mean
    return rot, trans


def estimate_rgbd_pose(
    true_pos: np.ndarray,
    true_yaw: float,
    clutter_level: float,
    lighting_var: float,
    rng: np.random.Generator,
    occlusion_active: bool = False,
) -> VisionMeasurement:
    """Generate a cluttered/noisy RGB-D frame and recover target pose via IRLS SVD.

    Parameters
    ----------
    true_pos:
        Ground-truth [x, y, z] position in meters.
    true_yaw:
        Ground-truth heading/yaw angle in radians.
    clutter_level:
        0.0..1.0 severity of background outlier points & jitter.
    lighting_var:
        0.0..1.0 lighting degradation causing depth range variance & dropouts.
    occlusion_active:
        If True, severe occlusion triggers low confidence / dropped detection.
    """
    true_pos = np.asarray(true_pos, dtype=float)
    r_true = _rot_z(true_yaw)
    world_model = (MODEL_POINTS_3D @ r_true.T) + true_pos

    # Simulate partial dropout when occlusion or heavy glare happens
    dropout_prob = min(0.85, 0.05 + 0.35 * lighting_var + (0.65 if occlusion_active else 0.0))
    depth_sigma = 0.004 + 0.018 * lighting_var + 0.010 * clutter_level

    # Duplicate model points across 3 views (24 target pts) + background clutter
    src_pts = np.vstack([MODEL_POINTS_3D, MODEL_POINTS_3D, MODEL_POINTS_3D])
    clean_dst = np.vstack([world_model, world_model, world_model])

    # Lighting bias + zero-mean Gaussian depth noise
    lighting_bias = rng.normal(0.0, 0.008 * lighting_var, size=(1, 3))
    noisy_dst = clean_dst + rng.normal(0.0, depth_sigma, size=clean_dst.shape) + lighting_bias

    # Inject clutter outliers into correspondence window
    n_pts = len(noisy_dst)
    n_outliers = int(round(n_pts * np.clip(0.05 + 0.45 * clutter_level, 0.0, 0.65)))
    is_outlier = np.zeros(n_pts, dtype=bool)
    if n_outliers > 0:
        outlier_idx = rng.choice(n_pts, size=n_outliers, replace=False)
        is_outlier[outlier_idx] = True
        noisy_dst[outlier_idx] += rng.normal(0.0, 0.16 + 0.25 * clutter_level, size=(n_outliers, 3))

    # Occlusion dropout check
    if rng.random() < dropout_prob * 0.45 and (occlusion_active or lighting_var > 0.78):
        return VisionMeasurement(
            valid=False,
            position=true_pos + rng.normal(0.0, 0.12, size=3),
            yaw=float(true_yaw),
            covariance_xy=np.eye(2) * 0.25,
            yaw_variance=0.4,
            inlier_ratio=0.0,
            confidence=0.08,
            rmse_mm=999.0,
            point_cloud=noisy_dst,
            inlier_mask=np.zeros(n_pts, dtype=bool),
        )

    # Iteratively Reweighted Least Squares (Huber-Tukey) Kabsch registration
    weights = np.ones(n_pts, dtype=float)
    rot_est = np.eye(3)
    trans_est = np.mean(noisy_dst, axis=0)
    huber_thresh = 0.032 + 0.025 * lighting_var

    for _ in range(5):
        rot_est, trans_est = _kabsch_weighted(src_pts, noisy_dst, weights)
        pred = (src_pts @ rot_est.T) + trans_est
        residuals = np.linalg.norm(noisy_dst - pred, axis=1)
        # Robust Tukey/Huber weight downweighting clutter spikes
        weights = np.where(residuals <= huber_thresh, 1.0, (huber_thresh / np.maximum(residuals, 1e-6)) ** 2)
        weights = np.where(residuals > 3.2 * huber_thresh, 1e-4, weights)

    pred = (src_pts @ rot_est.T) + trans_est
    residuals = np.linalg.norm(noisy_dst - pred, axis=1)
    inliers = residuals <= max(0.045, 2.2 * depth_sigma + 0.025)
    inlier_ratio = float(np.mean(inliers))
    if np.sum(inliers) >= 4:
        rmse_m = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
    else:
        rmse_m = float(np.sqrt(np.mean(residuals ** 2)))

    yaw_est = float(math.atan2(rot_est[1, 0], rot_est[0, 0]))
    confidence = float(np.clip(inlier_ratio * (1.0 - 0.35 * lighting_var) * (0.45 if occlusion_active else 1.0), 0.1, 0.99))

    # Adaptive measurement covariance scaled by empirical residual & clutter
    pos_var = (0.008 + 0.045 * clutter_level + 0.040 * lighting_var) ** 2 / max(confidence, 0.18)
    yaw_var = (0.015 + 0.075 * clutter_level + 0.060 * lighting_var) ** 2 / max(confidence, 0.18)

    return VisionMeasurement(
        valid=bool(confidence >= 0.24),
        position=trans_est,
        yaw=yaw_est,
        covariance_xy=np.array([[pos_var, 0.0], [0.0, pos_var]], dtype=float),
        yaw_variance=float(yaw_var),
        inlier_ratio=inlier_ratio,
        confidence=confidence,
        rmse_mm=float(rmse_m * 1000.0),
        point_cloud=noisy_dst,
        inlier_mask=inliers,
    )
