/**
 * High-DPI Canvas 2D Engineering Plots for KineMPC
 */

function prepCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(320, rect.width || canvas.width || 540);
  const h = Math.max(200, rect.height || canvas.height || 260);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawGrid(ctx, pad, w, h) {
  ctx.strokeStyle = "rgba(25, 24, 22, 0.07)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + ((h - pad.t - pad.b) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
  }
  for (let i = 0; i <= 5; i++) {
    const x = pad.l + ((w - pad.l - pad.r) * i) / 5;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, h - pad.b);
    ctx.stroke();
  }
}

export function drawPointCloud(canvas, points) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 44, r: 18, t: 24, b: 30 };
  drawGrid(ctx, pad, w, h);

  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillStyle = "#5c5852";
  ctx.fillText("IRLS-SVD Fiducial Inliers vs. Clutter Outliers (meters)", pad.l, 15);

  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const cx = pad.l + pw / 2;
  const cy = pad.t + ph / 2;
  const scale = Math.min(pw, ph) / 1.1;

  // Crosshair
  ctx.strokeStyle = "rgba(217, 119, 87, 0.35)";
  ctx.beginPath();
  ctx.moveTo(cx - 18, cy);
  ctx.lineTo(cx + 18, cy);
  ctx.moveTo(cx, cy - 18);
  ctx.lineTo(cx, cy + 18);
  ctx.stroke();

  if (!points || points.length === 0) return;

  for (const pt of points) {
    const sx = cx + pt.x * scale;
    const sy = cy - (pt.y || pt.z) * scale;
    if (pt.inlier) {
      ctx.fillStyle = "#0284c7";
      ctx.beginPath();
      ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.strokeStyle = "#d97757";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sx - 4, sy - 4);
      ctx.lineTo(sx + 4, sy + 4);
      ctx.moveTo(sx + 4, sy - 4);
      ctx.lineTo(sx - 4, sy + 4);
      ctx.stroke();
    }
  }
}

export function drawEKFChart(canvas, frames) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 48, r: 48, t: 24, b: 28 };
  drawGrid(ctx, pad, w, h);

  if (!frames || frames.length < 2) return;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const tMax = frames[frames.length - 1].t || 7.5;
  const covs = frames.map((f) => f.cov_trace || 0);
  const maxCov = Math.max(0.08, ...covs) * 1.15;
  const loads = frames.map((f) => f.payload_est_kg || 0);
  const maxLoad = Math.max(2.0, ...loads) * 1.2;

  // Covariance trace line (Cobalt)
  ctx.strokeStyle = "#0284c7";
  ctx.lineWidth = 2;
  ctx.beginPath();
  frames.forEach((f, idx) => {
    const x = pad.l + (f.t / tMax) * pw;
    const y = pad.t + ph - ((f.cov_trace || 0) / maxCov) * ph;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Online Disturbance / Payload estimate line (Claude Terracotta)
  ctx.strokeStyle = "#d97757";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  frames.forEach((f, idx) => {
    const x = pad.l + (f.t / tMax) * pw;
    const y = pad.t + ph - ((f.payload_est_kg || 0) / maxLoad) * ph;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Occlusion burst highlight
  const occFrames = frames.filter((f) => f.occlusion_active);
  if (occFrames.length > 0) {
    const x0 = pad.l + (occFrames[0].t / tMax) * pw;
    const x1 = pad.l + (occFrames[occFrames.length - 1].t / tMax) * pw;
    ctx.fillStyle = "rgba(220, 38, 38, 0.10)";
    ctx.fillRect(x0, pad.t, Math.max(4, x1 - x0), ph);
  }

  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillStyle = "#0284c7";
  ctx.fillText("tr(P) Covariance", pad.l, 15);
  ctx.fillStyle = "#c45d3b";
  ctx.fillText("Est. Payload / Drag", pad.l + 135, 15);
  ctx.fillStyle = "#dc2626";
  ctx.fillText("Vision Occlusion", w - 140, 15);
}

export function drawWorkspaceOverlay(canvas, suite) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 42, r: 20, t: 24, b: 28 };
  drawGrid(ctx, pad, w, h);

  if (!suite || !suite.active_episode) return;
  const ep = suite.active_episode;
  const emb = ep.embodiment;
  const ref = ep.reference_path || [];
  const cmp = suite.comparison_trajectories || {};

  // Determine spatial bounds
  let minX = emb === "rover" ? -2.9 : -0.2;
  let maxX = emb === "rover" ? 3.0 : 1.85;
  let minY = emb === "rover" ? -1.85 : 0.0;
  let maxY = emb === "rover" ? 1.85 : 1.75;

  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const mapX = (vx) => pad.l + ((vx - minX) / (maxX - minX)) * pw;
  const mapY = (vy) => pad.t + ph - ((vy - minY) / (maxY - minY)) * ph;

  // Draw obstacles
  for (const obs of ep.obstacles || []) {
    const ox = mapX(obs.x);
    const oy = mapY(emb === "rover" ? obs.y : obs.z);
    const rx = (obs.r / (maxX - minX)) * pw;
    ctx.fillStyle = "rgba(225, 29, 72, 0.22)";
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(ox, oy, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Reference path (dashed dark sand/amber)
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "rgba(180, 83, 9, 0.55)";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ref.forEach((p, idx) => {
    const x = mapX(p[0]);
    const y = mapY(emb === "rover" ? p[2] : p[1]);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  const styles = {
    pid: { color: "#d97757", label: "PID" },
    rl: { color: "#0f766e", label: "RL" },
    mpc: { color: "#0284c7", label: "EKF+MPC" },
  };

  for (const key of ["pid", "rl", "mpc"]) {
    const item = cmp[key];
    if (!item || !item.path) continue;
    ctx.strokeStyle = styles[key].color;
    ctx.lineWidth = key === "mpc" ? 2.5 : 1.6;
    ctx.beginPath();
    item.path.forEach((p, idx) => {
      const x = mapX(p[0]);
      const y = mapY(emb === "rover" ? p[2] : p[1]);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillStyle = "#0284c7";
  ctx.fillText("EKF+MPC", pad.l, 15);
  ctx.fillStyle = "#c45d3b";
  ctx.fillText("PID", pad.l + 75, 15);
  ctx.fillStyle = "#0f766e";
  ctx.fillText("RL Policy", pad.l + 120, 15);
  ctx.fillStyle = "#b45309";
  ctx.fillText("--- Ref", pad.l + 205, 15);
}

export function drawActuatorEnvelope(canvas, frames, embodiment) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 46, r: 18, t: 24, b: 28 };
  drawGrid(ctx, pad, w, h);
  if (!frames || frames.length < 2) return;

  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const tMax = frames[frames.length - 1].t || 7.5;
  const limit = embodiment === "arm" ? 32.0 : 4.5;

  // Hard saturation limit rails
  ctx.strokeStyle = "rgba(225, 29, 72, 0.55)";
  ctx.setLineDash([4, 4]);
  const yTop = pad.t + 6;
  const yBot = h - pad.b - 6;
  ctx.beginPath();
  ctx.moveTo(pad.l, yTop);
  ctx.lineTo(w - pad.r, yTop);
  ctx.moveTo(pad.l, yBot);
  ctx.lineTo(w - pad.r, yBot);
  ctx.stroke();
  ctx.setLineDash([]);

  const mapY = (val) => {
    const norm = Math.max(-1, Math.min(1, val / limit));
    return pad.t + ph * 0.5 - norm * (ph * 0.44);
  };

  const colors = ["#0284c7", "#d97757", "#0f766e"];
  const nCh = Math.min(3, (frames[0].u || []).length);
  for (let ch = 0; ch < nCh; ch++) {
    ctx.strokeStyle = colors[ch];
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    frames.forEach((f, idx) => {
      const x = pad.l + (f.t / tMax) * pw;
      const y = mapY(f.u[ch] || 0);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillStyle = "#0284c7";
  ctx.fillText(embodiment === "arm" ? "Tau 1/2/3 vs +/-32 Nm Bounds" : "Accel & Alpha vs Saturation Limits", pad.l, 15);
}

export function drawErrorComparison(canvas, suite) {
  const { ctx, w, h } = prepCanvas(canvas);
  const pad = { l: 48, r: 18, t: 24, b: 30 };
  drawGrid(ctx, pad, w, h);

  if (!suite || !suite.comparison_trajectories) return;
  const cmp = suite.comparison_trajectories;
  const keys = ["pid", "rl", "mpc"];
  const allErrs = keys.flatMap((k) => (cmp[k] ? cmp[k].errors_mm : [0]));
  const maxErr = Math.max(80, ...allErrs) * 1.1;
  const times = (cmp.mpc && cmp.mpc.times) || [];
  const tMax = times[times.length - 1] || 7.5;

  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  // Shock marker line around t = 3.1s
  const shockX = pad.l + (3.1 / tMax) * pw;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(249, 115, 22, 0.7)";
  ctx.beginPath();
  ctx.moveTo(shockX, pad.t);
  ctx.lineTo(shockX, h - pad.b);
  ctx.stroke();
  ctx.restore();

  const colors = { pid: "#d97757", rl: "#0f766e", mpc: "#0284c7" };
  for (const k of keys) {
    const item = cmp[k];
    if (!item) continue;
    ctx.strokeStyle = colors[k];
    ctx.lineWidth = k === "mpc" ? 2.5 : 1.7;
    ctx.beginPath();
    item.errors_mm.forEach((e, idx) => {
      const x = pad.l + ((item.times[idx] || 0) / tMax) * pw;
      const y = pad.t + ph - (e / maxErr) * ph;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  ctx.font = "11px JetBrains Mono, monospace";
  ctx.fillStyle = "#0284c7";
  ctx.fillText("EKF+MPC", pad.l, 15);
  ctx.fillStyle = "#c45d3b";
  ctx.fillText("PID", pad.l + 75, 15);
  ctx.fillStyle = "#0f766e";
  ctx.fillText("RL", pad.l + 120, 15);
  ctx.fillStyle = "#c45d3b";
  ctx.fillText("Payload Shock (t=3.1s)", shockX + 6, pad.t + 14);
  ctx.fillStyle = "#5c5852";
  ctx.fillText(`${Math.round(maxErr)} mm`, 4, pad.t + 10);
  ctx.fillText("0 mm", 10, h - pad.b);
}
