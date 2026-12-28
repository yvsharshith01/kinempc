"""Custom Robotics Mission & Telemetry File Ingestion and EKF/MPC Analyzer.

Supports two practical workflows from uploaded .csv or .json files:
  1. Custom Mission Plan (.json or .csv waypoints + optional obstacles):
     Interpolates uploaded rover XY or 3-DOF arm joint waypoints onto the 20 Hz
     physics loop and runs full EKF + MPC vs. PID vs. RL benchmarks.
  2. Recorded Sensor Telemetry Log (.csv with v_enc, w_imu, vis_x/y, px/py):
     Runs multi-rate RoverEKF sensor fusion directly over the uploaded log to
     audit sensor drift, vision outlier rejection, and tracking error, then
     replays the route through PID vs. EKF+MPC vs. RL for comparison.
"""

from __future__ import annotations

import csv
import io
import json
import math
from typing import Any
import numpy as np

from .ekf import RoverEKF, wrap_angle
from .simulator import run_simulation_suite


SAMPLE_ROVER_CSV = """t,px,py,v_enc,w_imu,vis_x,vis_y
0.00,-2.20,-0.90,0.42,0.18,-2.21,-0.88
0.50,-1.85,-0.45,0.78,0.24,-1.83,-0.47
1.00,-1.30,0.10,0.92,0.12,-1.32,0.12
1.50,-0.65,0.38,0.88,-0.22,-0.62,0.36
2.00,0.05,0.22,0.84,-0.35,0.08,0.19
2.50,0.68,-0.28,0.89,-0.20,1.45,-1.10
3.00,1.22,-0.48,0.85,0.26,1.20,-0.46
3.50,1.78,-0.10,0.86,0.34,1.80,-0.12
4.00,2.20,0.55,0.68,0.15,2.22,0.56
4.50,2.40,1.05,0.32,0.04,2.39,1.06
"""

SAMPLE_MISSION_JSON = json.dumps(
    {
        "name": "Warehouse Bypass Chicane",
        "embodiment": "rover",
        "payload_step_kg": 2.2,
        "imu_noise": 0.05,
        "vision_clutter": 0.30,
        "waypoints": [
            [-2.4, -1.0],
            [-1.3, -0.8],
            [-0.4, 0.35],
            [0.6, -0.45],
            [1.6, 0.4],
            [2.4, 1.1],
        ],
        "obstacles": [
            {"id": "custom_1", "x": -0.95, "y": 0.05, "r": 0.34, "label": "Forklift Zone"},
            {"id": "custom_2", "x": 0.45, "y": 0.32, "r": 0.32, "label": "Pallet Stack"},
            {"id": "custom_3", "x": 1.35, "y": -0.45, "r": 0.30, "label": "Conveyor Post"},
        ],
    },
    indent=2,
)


def _resample_points(points: np.ndarray, total_len: int) -> np.ndarray:
    """Resample an MxD polyline smoothly to total_len steps using arc-length/index interpolation."""
    m = len(points)
    t_src = np.linspace(0.0, 1.0, m)
    t_dst = np.linspace(0.0, 1.0, total_len)
    cols = [np.interp(t_dst, t_src, points[:, j]) for j in range(points.shape[1])]
    return np.column_stack(cols)


def _parse_json_upload(text: str, overrides: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("JSON upload must be an object containing waypoints or telemetry rows.")

    emb = str(overrides.get("embodiment") or data.get("embodiment") or "rover").lower()
    if emb not in ("rover", "arm"):
        emb = "rover"

    raw_wps = data.get("waypoints") or data.get("trajectory") or data.get("path")
    if not isinstance(raw_wps, list) or len(raw_wps) < 3:
        raise ValueError("JSON mission must include a 'waypoints' list with at least 3 points.")

    pts = np.asarray(raw_wps, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < (3 if emb == "arm" else 2):
        expected = "[q1, q2, q3]" if emb == "arm" else "[x, y]"
        raise ValueError(f"Expected {expected} rows in JSON 'waypoints'.")

    raw_obs = data.get("obstacles", [])
    obstacles: list[dict[str, Any]] = []
    for idx, obs in enumerate(raw_obs):
        if isinstance(obs, dict) and "x" in obs and ("y" in obs or "z" in obs):
            obstacles.append(
                {
                    "id": str(obs.get("id", f"obs_{idx + 1}")),
                    "x": float(obs["x"]),
                    "y": float(obs.get("y", 0.0)),
                    "z": float(obs.get("z", 0.0)),
                    "r": float(obs.get("r", 0.28)),
                    "h": float(obs.get("h", 0.65)),
                    "label": str(obs.get("label", f"Zone {idx + 1}")),
                }
            )

    cfg = {
        "embodiment": emb,
        "scenario": str(overrides.get("scenario") or "payload_step_shock"),
        "controller": str(overrides.get("controller") or "mpc"),
        "payload_step_kg": overrides.get("payload_step_kg", data.get("payload_step_kg", 2.2)),
        "imu_noise": overrides.get("imu_noise", data.get("imu_noise", 0.04)),
        "vision_clutter": overrides.get("vision_clutter", data.get("vision_clutter", 0.25)),
        "lighting_var": overrides.get("lighting_var", data.get("lighting_var", 0.20)),
        "mpc_horizon": int(overrides.get("mpc_horizon", data.get("mpc_horizon", 12))),
        "custom_waypoints": pts[:, : (3 if emb == "arm" else 2)],
        "custom_obstacles": obstacles if obstacles is not None else [],
    }
    suite = run_simulation_suite(cfg)
    suite["upload_summary"] = {
        "mode": "custom_mission_json",
        "mission_name": str(data.get("name", "Uploaded JSON Mission")),
        "input_points": len(pts),
        "input_obstacles": len(obstacles),
        "log_ekf_audit": None,
    }
    return suite


def _audit_telemetry_log(rows: list[dict[str, float]], has_sensors: bool) -> dict[str, Any] | None:
    """Run real RoverEKF over recorded CSV sensor columns to measure log RMSE & outlier rejections."""
    if not has_sensors or len(rows) < 3:
        return None

    r0 = rows[0]
    th0 = math.atan2(rows[1]["py"] - r0["py"], rows[1]["px"] - r0["px"])
    ekf = RoverEKF(
        initial_state=[r0["px"], r0["py"], th0, r0.get("v_enc", 0.5), r0.get("w_imu", 0.0), 0.0],
        imu_noise=0.03,
        encoder_noise=0.025,
    )

    ekf_errs_mm: list[float] = []
    vis_errs_mm: list[float] = []
    rejected = 0
    accepted = 0
    prev_t = r0["t"]

    for i, row in enumerate(rows):
        dt_step = max(0.02, min(0.5, row["t"] - prev_t)) if i > 0 else 0.05
        prev_t = row["t"]
        v_enc = row.get("v_enc", 0.6)
        w_imu = row.get("w_imu", 0.0)
        # Sub-step prediction at <= 0.05 s so coarse CSV logs do not suffer discretization drift
        n_sub = max(1, int(math.ceil(dt_step / 0.05)))
        dt_sub = dt_step / n_sub
        if i > 0:
            for _ in range(n_sub):
                ekf.predict(dt_sub, np.array([0.0, 0.0]), v_enc, w_imu)
                ekf.update_encoders_imu(v_enc, w_imu)

        vx = row.get("vis_x")
        vy = row.get("vis_y")
        if vx is not None and vy is not None:
            vis_errs_mm.append(math.hypot(vx - row["px"], vy - row["py"]) * 1000.0)
            th_est = float(ekf.x[2])
            diag = ekf.update_vision(np.array([vx, vy]), th_est, np.eye(2) * 0.025, 0.08)
            if diag.accepted:
                accepted += 1
            else:
                rejected += 1

        ekf_errs_mm.append(math.hypot(float(ekf.x[0]) - row["px"], float(ekf.x[1]) - row["py"]) * 1000.0)

    return {
        "rows_processed": len(rows),
        "raw_vision_rmse_mm": round(float(np.sqrt(np.mean(np.square(vis_errs_mm)))), 1) if vis_errs_mm else None,
        "ekf_fused_rmse_mm": round(float(np.sqrt(np.mean(np.square(ekf_errs_mm)))), 1),
        "vision_accepted": accepted,
        "vision_rejected_outliers": rejected,
        "estimated_gyro_bias": round(float(ekf.x[5]), 4),
    }


def _parse_csv_upload(text: str, filename: str, overrides: dict[str, Any]) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(text.strip()))
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")

    headers = {h.strip().lower(): h for h in reader.fieldnames if h}
    emb = str(overrides.get("embodiment") or "rover").lower()

    # Auto-detect 3-DOF arm CSV if q1, q2, q3 columns exist
    if {"q1", "q2", "q3"}.issubset(headers.keys()):
        emb = "arm"
        pts = []
        for row in reader:
            pts.append([float(row[headers["q1"]]), float(row[headers["q2"]]), float(row[headers["q3"]])])
        if len(pts) < 3:
            raise ValueError("Arm CSV must contain at least 3 rows of q1, q2, q3 angles.")
        arr = np.asarray(pts, dtype=float)
        cfg = {
            **overrides,
            "embodiment": "arm",
            "custom_waypoints": arr,
            "custom_obstacles": [],
        }
        suite = run_simulation_suite(cfg)
        suite["upload_summary"] = {
            "mode": "custom_arm_csv",
            "mission_name": filename,
            "input_points": len(arr),
            "input_obstacles": 0,
            "log_ekf_audit": None,
        }
        return suite

    # Rover XY waypoint or recorded telemetry CSV
    x_key = next((k for k in ("px", "x", "pos_x") if k in headers), None)
    y_key = next((k for k in ("py", "y", "pos_y") if k in headers), None)
    if not x_key or not y_key:
        raise ValueError("CSV must contain either (px, py) / (x, y) columns for Rover, or (q1, q2, q3) for 3-DOF Arm.")

    parsed_rows: list[dict[str, float]] = []
    has_sensors = any(k in headers for k in ("v_enc", "w_imu", "vis_x", "vis_y"))

    for idx, row in enumerate(reader):
        item: dict[str, float] = {
            "t": float(row[headers["t"]]) if "t" in headers and row[headers["t"]] else idx * 0.05,
            "px": float(row[headers[x_key]]),
            "py": float(row[headers[y_key]]),
        }
        for col in ("v_enc", "w_imu", "vis_x", "vis_y"):
            if col in headers and row[headers[col]] not in (None, ""):
                item[col] = float(row[headers[col]])
        parsed_rows.append(item)

    if len(parsed_rows) < 3:
        raise ValueError("CSV must contain at least 3 coordinate rows.")

    ekf_audit = _audit_telemetry_log(parsed_rows, has_sensors)
    waypoints = np.array([[r["px"], r["py"]] for r in parsed_rows], dtype=float)

    cfg = {
        **overrides,
        "embodiment": "rover",
        "custom_waypoints": waypoints,
        "custom_obstacles": [],
    }
    suite = run_simulation_suite(cfg)
    suite["upload_summary"] = {
        "mode": "telemetry_log_csv" if has_sensors else "waypoint_csv",
        "mission_name": filename,
        "input_points": len(parsed_rows),
        "input_obstacles": 0,
        "log_ekf_audit": ekf_audit,
    }
    if ekf_audit and ekf_audit.get("raw_vision_rmse_mm") is not None:
        suite.setdefault("validation_checks", []).append(
            {
                "name": "Uploaded Log EKF Noise & Glitch Rejection",
                "passed": bool(ekf_audit["ekf_fused_rmse_mm"] < ekf_audit["raw_vision_rmse_mm"]),
                "detail": (
                    f"Raw vision {ekf_audit['raw_vision_rmse_mm']} mm -> EKF fused {ekf_audit['ekf_fused_rmse_mm']} mm "
                    f"({ekf_audit['vision_rejected_outliers']} glitch outlier(s) rejected)"
                ),
            }
        )
    return suite


def analyze_uploaded_file(filename: str, content_text: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate and run custom simulation + EKF audit for an uploaded .csv or .json file."""
    if not content_text or not content_text.strip():
        raise ValueError("Uploaded file is empty.")

    lower = (filename or "").lower()
    cfg_overrides = dict(overrides or {})
    stripped = content_text.lstrip()

    if lower.endswith(".json") or stripped.startswith("{"):
        return _parse_json_upload(content_text, cfg_overrides)
    return _parse_csv_upload(content_text, filename or "uploaded.csv", cfg_overrides)
