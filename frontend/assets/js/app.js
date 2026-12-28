import { ProvingGround3D } from "./proving_ground3d.js";
import {
  drawActuatorEnvelope,
  drawEKFChart,
  drawErrorComparison,
  drawPointCloud,
  drawWorkspaceOverlay,
} from "./telemetry_charts.js";

const state = {
  embodiment: "rover",
  controller: "mpc",
  scenario: "payload_step_shock",
  payload_step_kg: 2.6,
  imu_noise: 0.04,
  vision_clutter: 0.25,
  lighting_var: 0.22,
  mpc_horizon: 12,
  paused: false,
  speed: 1.0,
  suite: null,
  ws: null,
  activeStage: "stageProving",
  currentFrameIdx: 0,
};

let proving3D = null;

function $(id) {
  return document.getElementById(id);
}

function updatePlaybackUI(frame, idx, total) {
  if (!frame) return;
  state.currentFrameIdx = idx;
  const scrubber = $("frameScrubber");
  if (scrubber) {
    scrubber.max = Math.max(0, total - 1);
    scrubber.value = idx;
  }

  $("hudTime").textContent = `${frame.t.toFixed(2)} s`;
  $("hudErr").textContent = `${frame.error_mm.toFixed(1)} mm`;
  $("hudClear").textContent = `${frame.clearance_mm.toFixed(1)} mm`;
  $("hudClear").style.color = frame.clearance_mm < 25 ? "#dc2626" : "#0f766e";
  $("hudSolver").textContent = `${frame.solver_ms.toFixed(2)} ms`;
  $("hudPayload").textContent = `${(frame.payload_est_kg ?? 0).toFixed(2)} kg`;

  const banner = $("hudAlertBanner");
  if (frame.occlusion_active) {
    banner.textContent = "VISION OCCLUDED // EKF RUNNING DEAD-RECKONING + NIS GATE";
    banner.classList.add("visible");
  } else if (frame.disturbance_active) {
    banner.textContent = `STEP PAYLOAD SHOCK ACTIVE (+${state.payload_step_kg.toFixed(1)} kg) // ADAPTIVE DISTURBANCE COMPENSATION`;
    banner.classList.add("visible");
  } else {
    banner.classList.remove("visible");
  }

  if (proving3D) {
    proving3D.updateFrame(frame, idx);
  }
}

function renderAllCharts() {
  if (!state.suite || !state.suite.active_episode) return;
  const ep = state.suite.active_episode;

  // Mini summary tiles on Proving Ground footer
  const m = ep.metrics;
  $("kpiSuccess").textContent = `${m.task_success_rate_pct}%`;
  $("kpiRmse").textContent = `${m.tracking_rmse_mm} mm`;
  $("kpiFreq").textContent = `${Math.round(m.loop_freq_hz)} Hz`;
  $("kpiRecovery").textContent = `${m.disturbance_recovery_s} s`;

  drawPointCloud($("cloudCanvas"), ep.point_cloud_sample);
  drawEKFChart($("ekfCanvas"), ep.frames);
  drawWorkspaceOverlay($("workspaceCanvas"), state.suite);
  drawActuatorEnvelope($("actuatorCanvas"), ep.frames, ep.embodiment);
  drawErrorComparison($("errorCompareCanvas"), state.suite);
  renderBenchmarkTable(state.suite.benchmark_matrix || []);
  updatePlainEnglishInsights(state.suite);
}

function updatePlainEnglishInsights(suite) {
  const ep = suite.active_episode;
  const m = ep.metrics;
  const rows = suite.benchmark_matrix || [];
  const mpc = rows.find((r) => r.key === "mpc") || m;
  const pid = rows.find((r) => r.key === "pid") || m;
  const rl = rows.find((r) => r.key === "rl") || m;
  const embLabel = ep.embodiment === "arm" ? "3-DOF robotic arm" : "autonomous rover";

  // Point-cloud stats
  const cloud = ep.point_cloud_sample || [];
  const inliers = cloud.filter((p) => p.inlier).length;
  const inlierPct = cloud.length ? Math.round((inliers / cloud.length) * 100) : 0;
  const lastLoad = (ep.frames[ep.frames.length - 1] && ep.frames[ep.frames.length - 1].payload_est_kg) || 0;

  if ($("perceptionHeadline")) {
    $("perceptionHeadline").textContent =
      `Target locked cleanly (${inlierPct}% real marker points vs. background clutter) and ${m.nis_accept_pct}% sensor glitch gating passed.`;
    $("perceptionSub").textContent =
      `While navigating the ${embLabel} through cluttered depth readings and a 0.75 s camera blackout, wheel/joint sensors preserved smooth state tracking and estimated ${lastLoad.toFixed(1)} kg of extra load.`;
    $("insightCloudStat").textContent = `Real Marker Points Kept: ${inliers}/${cloud.length} (${inlierPct}%)`;
    $("insightNisStat").textContent = `Valid Camera Updates Accepted: ${m.nis_accept_pct}%`;
    $("insightLoadStat").textContent = `Auto-Detected Extra Weight: ${lastLoad.toFixed(2)} kg (True: ${suite.config.payload_step_kg.toFixed(1)} kg)`;
  }

  // Horizon & Safety
  if ($("horizonHeadline")) {
    const gapText = m.collisions === 0
      ? `cleared every obstacle safely with ${m.min_clearance_mm} mm to spare`
      : `brushed an obstacle boundary (${m.collisions} threshold overlaps)`;
    $("horizonHeadline").textContent =
      `Active controller (${ep.controller.toUpperCase()}) ${gapText} while planning ${suite.config.mpc_horizon} steps ahead.`;
    $("horizonSub").textContent =
      `Compared with reactive PID (${pid.collisions} obstacle collisions, ${pid.tracking_rmse_mm} mm avg deviation), lookahead optimization anticipates turns and stays inside safe motor bounds at ${Math.round(m.loop_freq_hz)} Hz.`;
    $("insightClearStat").textContent = `Minimum Obstacle Clearance: ${m.min_clearance_mm} mm`;
    $("insightSolveStat").textContent = `Decision Rate: ${Math.round(m.loop_freq_hz)} updates/sec (${m.solver_mean_ms} ms)`;
    $("insightColStat").textContent = `Active Collisions: ${m.collisions} · PID Collisions: ${pid.collisions}`;
  }

  // Benchmark Summary
  if ($("benchHeadline")) {
    const errImprove = pid.tracking_rmse_mm > 0
      ? Math.max(0, Math.round(((pid.tracking_rmse_mm - mpc.tracking_rmse_mm) / pid.tracking_rmse_mm) * 100))
      : 0;
    $("benchHeadline").textContent =
      `Result: EKF + MPC achieves ${mpc.task_success_rate_pct}% mission success—cutting path error by ${errImprove}% compared to traditional PID (${mpc.tracking_rmse_mm} mm vs. ${pid.tracking_rmse_mm} mm).`;
    $("benchSub").textContent =
      `Under identical sensor noise (${Math.round(suite.config.vision_clutter * 100)}% clutter) and a +${suite.config.payload_step_kg.toFixed(1)} kg payload shock on the ${embLabel}, EKF + MPC recorded ${mpc.collisions} collisions vs. ${pid.collisions} (PID) and ${rl.collisions} (RL).`;
  }

  // Stress Test Lab summary tiles
  if ($("faultSuccess")) {
    $("faultSuccess").textContent = `${m.task_success_rate_pct}%`;
    $("faultRmse").textContent = `${m.tracking_rmse_mm} mm`;
    $("faultCollisions").textContent = `${m.collisions}`;
    $("faultCollisions").style.color = m.collisions > 0 ? "#dc2626" : "#0f766e";
    $("faultClearance").textContent = `${m.min_clearance_mm} mm`;
  }

  // Live Authenticity Validation Checks
  const checksHost = $("validationChecksHost");
  if (checksHost && Array.isArray(suite.validation_checks)) {
    checksHost.innerHTML = suite.validation_checks
      .map((chk) => {
        const badgeCls = chk.passed ? "pass" : "warn";
        const badgeTxt = chk.passed ? "PASS" : "CHECK";
        return `
          <div class="check-pill">
            <span class="check-badge ${badgeCls}">${badgeTxt}</span>
            <div>
              <div style="font-weight:600;font-size:13px;color:var(--ink-primary);">${chk.name}</div>
              <div style="font-size:12px;color:var(--ink-secondary);margin-top:2px;">${chk.detail}</div>
            </div>
          </div>
        `;
      })
      .join("");
  }
}

function renderBenchmarkTable(rows) {
  const tbody = $("benchTableBody");
  const barsHost = $("benchBarsHost");
  if (!tbody || !barsHost) return;

  tbody.innerHTML = rows
    .map((r) => {
      const cls = r.key === "mpc" ? "tag-mpc" : r.key === "pid" ? "tag-pid" : "tag-rl";
      const label = r.key === "mpc" ? "EKF + MPC" : r.key === "pid" ? "PID Baseline" : "RL Policy";
      return `
        <tr>
          <td><span class="tag-badge ${cls}">${label}</span></td>
          <td class="mono">${r.task_success_rate_pct}%</td>
          <td class="mono">${r.tracking_rmse_mm} mm</td>
          <td class="mono">${r.settling_time_s} s</td>
          <td class="mono">${r.disturbance_recovery_s} s</td>
          <td class="mono">${Math.round(r.loop_freq_hz)} Hz</td>
          <td class="mono">${r.min_clearance_mm} mm</td>
        </tr>
      `;
    })
    .join("");

  const maxRmse = Math.max(40, ...rows.map((r) => r.tracking_rmse_mm));
  barsHost.innerHTML = rows
    .map((r) => {
      const color = r.key === "mpc" ? "#0284c7" : r.key === "pid" ? "#d97757" : "#0f766e";
      const label = r.key === "mpc" ? "EKF + MPC" : r.key === "pid" ? "PID" : "RL Policy";
      const wPct = Math.max(8, Math.round((r.tracking_rmse_mm / maxRmse) * 100));
      return `
        <div style="margin-bottom: 14px;">
          <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:5px;">
            <span>${label} — Tracking RMSE &amp; Success</span>
            <span style="font-family:var(--mono);color:${color};">${r.tracking_rmse_mm} mm · ${r.task_success_rate_pct}%</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${wPct}%;background:${color};"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function buildPayloadConfig() {
  return {
    embodiment: state.embodiment,
    controller: state.controller,
    scenario: state.scenario,
    payload_step_kg: state.payload_step_kg,
    imu_noise: state.imu_noise,
    vision_clutter: state.vision_clutter,
    lighting_var: state.lighting_var,
    mpc_horizon: state.mpc_horizon,
  };
}

async function runFullSimulation() {
  const cfg = buildPayloadConfig();
  const res = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  const suite = await res.json();
  state.suite = suite;
  if (proving3D && suite.active_episode) {
    proving3D.loadSceneMeta(
      suite.active_episode.embodiment,
      suite.active_episode.obstacles,
      suite.active_episode.reference_path
    );
    updatePlaybackUI(suite.active_episode.frames[0], 0, suite.active_episode.frames.length);
  }
  renderAllCharts();

  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ action: "configure", config: cfg }));
  }
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const url = `${proto}://${location.host}/ws/telemetry?embodiment=${state.embodiment}&controller=${state.controller}&scenario=${state.scenario}`;
  const ws = new WebSocket(url);
  state.ws = ws;

  ws.onopen = () => {
    $("wsLabel").textContent = "TELEMETRY 20 Hz";
    $("wsDot").classList.remove("paused");
  };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "suite_ready") {
      if (proving3D) {
        proving3D.loadSceneMeta(msg.config.embodiment, msg.obstacles, msg.reference_path);
      }
    } else if (msg.type === "telemetry") {
      updatePlaybackUI(msg.frame, msg.index, msg.total);
    }
  };

  ws.onclose = () => {
    $("wsLabel").textContent = "RECONNECTING";
    $("wsDot").classList.add("paused");
    setTimeout(connectWebSocket, 1800);
  };
}

function bindUI() {
  // Bottom Floating Mission Dock stage tabs
  document.querySelectorAll(".dock-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.stage;
      state.activeStage = target;
      document.querySelectorAll(".dock-tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".stage-view").forEach((s) => s.classList.toggle("active", s.id === target));
      setTimeout(renderAllCharts, 25);
    });
  });

  // Embodiment switch (Rover vs Arm)
  document.querySelectorAll("[data-emb]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.embodiment = btn.dataset.emb;
      document.querySelectorAll("[data-emb]").forEach((b) => b.classList.toggle("active", b === btn));
      runFullSimulation();
    });
  });

  // Controller switch (MPC vs PID vs RL)
  document.querySelectorAll("[data-ctrl]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.controller = btn.dataset.ctrl;
      document.querySelectorAll("[data-ctrl]").forEach((b) => b.classList.toggle("active", b === btn));
      runFullSimulation();
    });
  });

  // Camera buttons
  document.querySelectorAll("[data-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b === btn));
      if (proving3D) proving3D.setCameraPreset(btn.dataset.cam);
    });
  });

  // Play / Pause & Speed & Scrubber
  $("playPauseBtn").addEventListener("click", () => {
    state.paused = !state.paused;
    $("playPauseBtn").textContent = state.paused ? "Resume" : "Pause";
    $("wsDot").classList.toggle("paused", state.paused);
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: state.paused ? "pause" : "resume" }));
    }
  });

  $("speedBtn").addEventListener("click", () => {
    const speeds = [0.5, 1.0, 2.0];
    const next = speeds[(speeds.indexOf(state.speed) + 1) % speeds.length];
    state.speed = next;
    $("speedBtn").textContent = `${next}x`;
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: "set_speed", speed: next }));
    }
  });

  $("frameScrubber").addEventListener("input", (e) => {
    const idx = Number(e.target.value);
    if (state.suite && state.suite.active_episode && state.suite.active_episode.frames[idx]) {
      updatePlaybackUI(state.suite.active_episode.frames[idx], idx, state.suite.active_episode.frames.length);
    }
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ action: "seek", index: idx }));
    }
  });

  // Fault Injection Sliders
  const sliderBindings = [
    ["sliderPayload", "valPayload", "payload_step_kg", (v) => `${v.toFixed(1)} kg`],
    ["sliderImu", "valImu", "imu_noise", (v) => v.toFixed(2)],
    ["sliderClutter", "valClutter", "vision_clutter", (v) => `${Math.round(v * 100)}%`],
    ["sliderLighting", "valLighting", "lighting_var", (v) => `${Math.round(v * 100)}%`],
    ["sliderHorizon", "valHorizon", "mpc_horizon", (v) => `${Math.round(v)} steps`],
  ];

  for (const [id, labelId, key, fmt] of sliderBindings) {
    $(id).addEventListener("input", (e) => {
      const val = Number(e.target.value);
      state[key] = val;
      $(labelId).textContent = fmt(val);
    });
  }

  $("applyFaultsBtn").addEventListener("click", () => {
    runFullSimulation();
  });

  // Scenario Presets
  document.querySelectorAll("[data-preset]").forEach((card) => {
    card.addEventListener("click", async () => {
      state.scenario = card.dataset.preset;
      document.querySelectorAll("[data-preset]").forEach((c) => c.classList.toggle("active", c === card));
      // Fetch preset defaults to sync sliders cleanly
      const pRes = await fetch("/api/presets");
      const pJson = await pRes.json();
      const sc = pJson.scenarios[state.scenario];
      if (sc) {
        state.payload_step_kg = sc.payload_step_kg;
        state.imu_noise = sc.imu_noise;
        state.vision_clutter = sc.vision_clutter;
        state.lighting_var = sc.lighting_var;
        $("sliderPayload").value = sc.payload_step_kg;
        $("valPayload").textContent = `${sc.payload_step_kg.toFixed(1)} kg`;
        $("sliderImu").value = sc.imu_noise;
        $("valImu").textContent = sc.imu_noise.toFixed(2);
        $("sliderClutter").value = sc.vision_clutter;
        $("valClutter").textContent = `${Math.round(sc.vision_clutter * 100)}%`;
        $("sliderLighting").value = sc.lighting_var;
        $("valLighting").textContent = `${Math.round(sc.lighting_var * 100)}%`;
      }
      runFullSimulation();
    });
  });

  window.addEventListener("resize", renderAllCharts);

  // Custom File Upload + Sample Upload Testing
  const dropZone = $("uploadDropZone");
  const fileInput = $("missionFileInput");
  if (dropZone && fileInput) {
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleUploadedFile(file);
    });
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleUploadedFile(file);
      fileInput.value = "";
    });
  }

  if ($("runSampleCsvBtn")) {
    $("runSampleCsvBtn").addEventListener("click", () => runSampleUpload("csv", "sample_telemetry_log.csv"));
  }
  if ($("runSampleJsonBtn")) {
    $("runSampleJsonBtn").addEventListener("click", () => runSampleUpload("json", "sample_warehouse_map.json"));
  }
  if ($("resetBuiltInBtn")) {
    $("resetBuiltInBtn").addEventListener("click", async () => {
      const box = $("uploadStatusBox");
      if (box) {
        box.className = "upload-receipt";
        box.textContent = "Switched back to built-in default physics course.";
      }
      await runFullSimulation();
    });
  }
}

async function applyUploadedSuite(suite) {
  state.suite = suite;
  state.embodiment = suite.config.embodiment;
  state.controller = suite.config.controller;
  document.querySelectorAll("[data-emb]").forEach((b) => b.classList.toggle("active", b.dataset.emb === state.embodiment));
  document.querySelectorAll("[data-ctrl]").forEach((b) => b.classList.toggle("active", b.dataset.ctrl === state.controller));

  if (proving3D && suite.active_episode) {
    proving3D.loadSceneMeta(
      suite.active_episode.embodiment,
      suite.active_episode.obstacles,
      suite.active_episode.reference_path
    );
    updatePlaybackUI(suite.active_episode.frames[0], 0, suite.active_episode.frames.length);
  }
  renderAllCharts();

  if (state.ws && state.ws.readyState === WebSocket.OPEN && suite.active_episode) {
    state.ws.send(
      JSON.stringify({
        action: "load_frames",
        config: suite.config,
        obstacles: suite.active_episode.obstacles,
        reference_path: suite.active_episode.reference_path,
        frames: suite.active_episode.frames,
      })
    );
  }

  const box = $("uploadStatusBox");
  const up = suite.upload_summary;
  if (box && up) {
    box.className = "upload-receipt success";
    let html = `<strong>Analyzed:</strong> ${up.mission_name} (${up.input_points} points, ${up.input_obstacles} custom obstacles).`;
    if (up.log_ekf_audit) {
      const a = up.log_ekf_audit;
      html += `<br><strong>EKF Log Audit:</strong> Raw Vision RMSE ${a.raw_vision_rmse_mm} mm → EKF Fused RMSE <strong>${a.ekf_fused_rmse_mm} mm</strong> · Rejected ${a.vision_rejected_outliers} outlier spike(s) · Est. Gyro Bias ${a.estimated_gyro_bias} rad/s.`;
    }
    html += `<br>Switch to <strong>3D Proving Ground</strong> or <strong>Controller Scorecard</strong> below to inspect the replay.`;
    box.innerHTML = html;
  }
}

async function handleUploadedFile(file) {
  const box = $("uploadStatusBox");
  if (box) {
    box.className = "upload-receipt";
    box.textContent = `Uploading and running EKF/MPC analysis on ${file.name}...`;
  }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("config", JSON.stringify(buildPayloadConfig()));

  const res = await fetch("/api/upload-analyze", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    if (box) {
      box.className = "upload-receipt error";
      box.textContent = `Upload error: ${data.error || "Invalid file format"}`;
    }
    return;
  }
  await applyUploadedSuite(data);
}

async function runSampleUpload(fmt, filename) {
  const box = $("uploadStatusBox");
  if (box) {
    box.className = "upload-receipt";
    box.textContent = `Fetching ${filename} and running upload analyzer...`;
  }
  const sampleRes = await fetch(`/api/sample-file?format=${fmt}`);
  const sampleText = await sampleRes.text();
  const res = await fetch("/api/upload-analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename, content: sampleText, config: buildPayloadConfig() }),
  });
  const data = await res.json();
  if (res.ok) {
    await applyUploadedSuite(data);
  }
}

window.addEventListener("DOMContentLoaded", async () => {
  proving3D = new ProvingGround3D($("threeStage"));
  bindUI();
  await runFullSimulation();
  connectWebSocket();
});
