"""End-to-end unit and live ASGI/WebSocket verification for KineMPC."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import threading
import time
import unittest
import urllib.request

import numpy as np
import uvicorn
import websockets

from kinempc.ekf import ArmEKF, RoverEKF
from kinempc.perception import estimate_rgbd_pose
from kinempc.server import app
from kinempc.simulator import run_simulation_suite
from kinempc.upload_analyzer import SAMPLE_MISSION_JSON, SAMPLE_ROVER_CSV, analyze_uploaded_file


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _open_local(url_or_req, timeout: float = 8.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url_or_req, timeout=timeout)


class TestKineMPCModules(unittest.TestCase):
    def test_rgbd_irls_pose_recovery_rejects_outliers(self) -> None:
        rng = np.random.default_rng(12)
        meas = estimate_rgbd_pose(
            true_pos=np.array([1.2, -0.4, 0.12]),
            true_yaw=0.45,
            clutter_level=0.35,
            lighting_var=0.15,
            rng=rng,
            occlusion_active=False,
        )
        self.assertTrue(meas.valid)
        self.assertLess(np.linalg.norm(meas.position[:2] - np.array([1.2, -0.4])), 0.12)
        self.assertGreater(meas.inlier_ratio, 0.35)

    def test_rover_and_arm_ekf_updates(self) -> None:
        r_ekf = RoverEKF(initial_state=[0.0, 0.0, 0.0, 0.5, 0.0, 0.0])
        r_ekf.predict(0.05, np.array([0.4, 0.1]), 0.52, 0.11)
        r_ekf.update_encoders_imu(0.52, 0.11)
        diag = r_ekf.update_vision(np.array([0.025, 0.0]), 0.005, np.eye(2) * 0.01, 0.02)
        self.assertTrue(diag.accepted)
        self.assertGreater(diag.cov_trace, 0.0)

        a_ekf = ArmEKF(initial_q=np.array([0.7, -0.6, 0.2]))
        a_ekf.predict(0.05, np.array([12.0, 4.0, 1.0]), np.array([0.7, -0.6, 0.2]), np.zeros(3))
        a_ekf.update_encoders(np.array([0.7, -0.6, 0.2]), np.zeros(3), ee_accel_residual=1.5)
        self.assertGreater(a_ekf.x[6], 0.0)

    def test_dual_mode_simulation_suite_metrics(self) -> None:
        for embodiment in ("rover", "arm"):
            suite = run_simulation_suite(
                {
                    "embodiment": embodiment,
                    "scenario": "payload_step_shock",
                    "controller": "mpc",
                    "seed": 7,
                }
            )
            self.assertEqual(suite["active_episode"]["embodiment"], embodiment)
            self.assertEqual(len(suite["active_episode"]["frames"]), 150)
            self.assertEqual(len(suite["benchmark_matrix"]), 3)
            mpc_row = next(r for r in suite["benchmark_matrix"] if r["key"] == "mpc")
            pid_row = next(r for r in suite["benchmark_matrix"] if r["key"] == "pid")
            self.assertGreater(mpc_row["loop_freq_hz"], 20.0)
            self.assertGreater(mpc_row["task_success_rate_pct"], 50.0)
            self.assertGreater(len(suite["active_episode"]["frames"][0]["horizon"]), 2)
            self.assertGreater(pid_row["tracking_rmse_mm"], 0.0)


class TestKineMPCServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(50):
            try:
                with _open_local(f"http://127.0.0.1:{cls.port}/api/health", timeout=0.5) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=3.0)

    def test_http_endpoints_and_ui_clean(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        with _open_local(f"{base}/") as r:
            html = r.read().decode("utf-8")
        self.assertEqual(r.status, 200)
        self.assertIn("Kine<span>MPC</span>", html)
        self.assertNotIn("Track 4", html)
        self.assertNotIn("09 ·", html)

        with _open_local(f"{base}/api/presets") as r:
            presets = json.loads(r.read().decode("utf-8"))
        self.assertIn("payload_step_shock", presets["scenarios"])

        req = urllib.request.Request(
            f"{base}/api/simulate",
            data=json.dumps({"embodiment": "arm", "controller": "mpc"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _open_local(req) as r:
            sim = json.loads(r.read().decode("utf-8"))
        self.assertEqual(sim["config"]["embodiment"], "arm")
        self.assertEqual(len(sim["benchmark_matrix"]), 3)

    def test_websocket_telemetry_stream_and_configure(self) -> None:
        async def _run_ws() -> None:
            uri = f"ws://127.0.0.1:{self.port}/ws/telemetry?embodiment=rover&controller=mpc"
            async with websockets.connect(uri, proxy=None) as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), timeout=4.0))
                self.assertEqual(first["type"], "suite_ready")
                self.assertEqual(first["config"]["embodiment"], "rover")

                second = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                self.assertEqual(second["type"], "telemetry")
                self.assertIn("error_mm", second["frame"])

                await ws.send(json.dumps({"action": "configure", "config": {"embodiment": "arm"}}))
                # Drain telemetry until updated suite_ready arrives
                reconfigured = None
                for _ in range(15):
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                    if msg.get("type") == "suite_ready":
                        reconfigured = msg
                        break
                self.assertIsNotNone(reconfigured)
                self.assertEqual(reconfigured["config"]["embodiment"], "arm")

        asyncio.run(_run_ws())

    def test_upload_analyzer_csv_and_json(self) -> None:
        csv_suite = analyze_uploaded_file("telemetry.csv", SAMPLE_ROVER_CSV)
        self.assertEqual(csv_suite["upload_summary"]["mode"], "telemetry_log_csv")
        audit = csv_suite["upload_summary"]["log_ekf_audit"]
        self.assertIsNotNone(audit)
        self.assertGreaterEqual(audit["vision_rejected_outliers"], 1)
        self.assertEqual(len(csv_suite["benchmark_matrix"]), 3)

        json_suite = analyze_uploaded_file("mission.json", SAMPLE_MISSION_JSON)
        self.assertEqual(json_suite["upload_summary"]["mode"], "custom_mission_json")
        self.assertEqual(len(json_suite["active_episode"]["obstacles"]), 3)

        arm_csv = "q1,q2,q3\n0.6,-0.7,0.1\n0.8,-0.5,0.0\n0.9,-0.6,-0.1\n0.7,-0.8,0.2\n"
        arm_suite = analyze_uploaded_file("arm_wps.csv", arm_csv)
        self.assertEqual(arm_suite["config"]["embodiment"], "arm")

        with self.assertRaises(ValueError):
            analyze_uploaded_file("bad.csv", "foo,bar\n1,2\n")

    def test_all_four_demo_files_pass_authenticity_checks(self) -> None:
        demo_dir = Path(__file__).resolve().parent.parent / "demo_files"
        files = sorted(demo_dir.glob("*"))
        self.assertEqual(len(files), 4)
        for p in files:
            suite = analyze_uploaded_file(p.name, p.read_text(encoding="utf-8"))
            self.assertIn("validation_checks", suite)
            for chk in suite["validation_checks"]:
                self.assertTrue(chk["passed"], f"{p.name} failed check: {chk}")

    def test_http_upload_and_sample_endpoints(self) -> None:
        base = f"http://127.0.0.1:{self.port}"
        with _open_local(f"{base}/api/sample-file?format=csv") as r:
            self.assertEqual(r.status, 200)
            sample_csv = r.read().decode("utf-8")
        self.assertIn("v_enc", sample_csv)

        # Multipart form upload test
        boundary = "----KineMPCTestBoundary789"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="log.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
            f"{sample_csv}\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/upload-analyze",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with _open_local(req) as r:
            res = json.loads(r.read().decode("utf-8"))
        self.assertEqual(r.status, 200)
        self.assertEqual(res["upload_summary"]["mode"], "telemetry_log_csv")
        self.assertEqual(len(res["benchmark_matrix"]), 3)


if __name__ == "__main__":
    unittest.main()
