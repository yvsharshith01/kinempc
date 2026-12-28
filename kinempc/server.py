"""Starlette ASGI & WebSocket Server for KineMPC Robotics Proving Ground."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect
import uvicorn

from .simulator import SCENARIO_PRESETS, run_simulation_suite
from .upload_analyzer import SAMPLE_MISSION_JSON, SAMPLE_ROVER_CSV, analyze_uploaded_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"


async def index(request) -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


async def health(request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "service": "kinempc",
            "modes": ["rover", "arm"],
            "controllers": ["mpc", "pid", "rl"],
        }
    )


async def presets(request) -> JSONResponse:
    return JSONResponse(
        {
            "scenarios": SCENARIO_PRESETS,
            "embodiments": [
                {"id": "rover", "label": "Autonomous Rover (Unicycle + EKF + Horizon MPC)"},
                {"id": "arm", "label": "3-DOF Manipulator Arm (Payload EKF + Joint MPC)"},
            ],
            "controllers": [
                {"id": "mpc", "label": "EKF + Constrained MPC"},
                {"id": "pid", "label": "Cascaded PID Baseline"},
                {"id": "rl", "label": "Neural RL Policy"},
            ],
        }
    )


async def simulate(request) -> JSONResponse:
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        body = {}
    suite = await asyncio.to_thread(run_simulation_suite, body)
    return JSONResponse(suite)


async def sample_file(request) -> PlainTextResponse:
    fmt = request.query_params.get("format", "csv").lower()
    if fmt == "json":
        return PlainTextResponse(
            SAMPLE_MISSION_JSON,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="kinempc_mission_sample.json"'},
        )
    return PlainTextResponse(
        SAMPLE_ROVER_CSV,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="kinempc_telemetry_sample.csv"'},
    )


async def upload_analyze(request) -> JSONResponse:
    """Ingest a user-uploaded .csv telemetry/waypoint log or .json mission file and analyze it."""
    content_type = request.headers.get("content-type", "")
    filename = "uploaded.csv"
    text = ""
    overrides: dict[str, Any] = {}

    if "multipart/form-data" in content_type:
        form = await request.form()
        try:
            uploaded = form.get("file")
            if uploaded is None:
                return JSONResponse({"error": "Missing 'file' field in multipart upload."}, status_code=400)
            filename = getattr(uploaded, "filename", "uploaded.csv") or "uploaded.csv"
            raw_bytes = await uploaded.read()
            text = raw_bytes.decode("utf-8-sig", errors="replace")
            raw_cfg = form.get("config")
            if isinstance(raw_cfg, str) and raw_cfg.strip():
                try:
                    overrides = json.loads(raw_cfg)
                except json.JSONDecodeError:
                    overrides = {}
        finally:
            await form.close()
    else:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid upload payload."}, status_code=400)
        filename = str(body.get("filename", "uploaded.csv"))
        text = str(body.get("content", ""))
        overrides = dict(body.get("config") or {})

    try:
        suite = await asyncio.to_thread(analyze_uploaded_file, filename, text, overrides)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(suite)


async def telemetry_ws(websocket: WebSocket) -> None:
    """Stream live 20 Hz robotics telemetry frames + handle runtime control commands."""
    await websocket.accept()
    config: dict[str, Any] = {
        "embodiment": websocket.query_params.get("embodiment", "rover"),
        "scenario": websocket.query_params.get("scenario", "payload_step_shock"),
        "controller": websocket.query_params.get("controller", "mpc"),
    }
    try:
        suite = await asyncio.to_thread(run_simulation_suite, config)
        frames = suite["active_episode"]["frames"]
        cursor = 0
        paused = False
        speed = 1.0

        # Send initial full benchmark snapshot for charts & obstacles
        await websocket.send_text(
            json.dumps(
                {
                    "type": "suite_ready",
                    "config": suite["config"],
                    "obstacles": suite["active_episode"]["obstacles"],
                    "reference_path": suite["active_episode"]["reference_path"],
                    "point_cloud_sample": suite["active_episode"]["point_cloud_sample"],
                    "benchmark_matrix": suite["benchmark_matrix"],
                    "comparison_trajectories": suite["comparison_trajectories"],
                    "total_frames": len(frames),
                }
            )
        )

        while True:
            # Non-blocking check for incoming commands
            try:
                msg_raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                cmd = json.loads(msg_raw)
                action = cmd.get("action")
                if action == "pause":
                    paused = True
                elif action == "resume":
                    paused = False
                elif action == "set_speed":
                    speed = float(max(0.25, min(3.0, cmd.get("speed", 1.0))))
                elif action == "seek":
                    cursor = int(max(0, min(len(frames) - 1, cmd.get("index", 0))))
                elif action == "load_frames":
                    frames = cmd.get("frames") or frames
                    cursor = 0
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "suite_ready",
                                "config": cmd.get("config", config),
                                "obstacles": cmd.get("obstacles", []),
                                "reference_path": cmd.get("reference_path", []),
                                "point_cloud_sample": [],
                                "benchmark_matrix": [],
                                "comparison_trajectories": {},
                                "total_frames": len(frames),
                            }
                        )
                    )
                elif action == "configure":
                    new_cfg = cmd.get("config", {})
                    config.update(new_cfg)
                    suite = await asyncio.to_thread(run_simulation_suite, config)
                    frames = suite["active_episode"]["frames"]
                    cursor = 0
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "suite_ready",
                                "config": suite["config"],
                                "obstacles": suite["active_episode"]["obstacles"],
                                "reference_path": suite["active_episode"]["reference_path"],
                                "point_cloud_sample": suite["active_episode"]["point_cloud_sample"],
                                "benchmark_matrix": suite["benchmark_matrix"],
                                "comparison_trajectories": suite["comparison_trajectories"],
                                "total_frames": len(frames),
                            }
                        )
                    )
            except asyncio.TimeoutError:
                pass
            except json.JSONDecodeError:
                pass

            if not paused and frames:
                frame = frames[cursor]
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "telemetry",
                            "index": cursor,
                            "total": len(frames),
                            "frame": frame,
                        }
                    )
                )
                cursor = (cursor + 1) % len(frames)

            await asyncio.sleep(0.05 / speed)
    except WebSocketDisconnect:
        return


routes = [
    Route("/", index),
    Route("/api/health", health),
    Route("/api/presets", presets),
    Route("/api/simulate", simulate, methods=["POST"]),
    Route("/api/sample-file", sample_file),
    Route("/api/upload-analyze", upload_analyze, methods=["POST"]),
    WebSocketRoute("/ws/telemetry", telemetry_ws),
]

if ASSETS_DIR.exists():
    routes.append(Mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets"))

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def main() -> None:
    uvicorn.run("kinempc.server:app", host="127.0.0.1", port=8009, reload=False)


if __name__ == "__main__":
    main()
