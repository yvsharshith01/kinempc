/**
 * KineMPC Three.js 3D Proving Ground Renderer
 * Dual-mode: Autonomous Rover Navigation & 3-DOF Articulated Manipulator Arm
 */
export class ProvingGround3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.cameraMode = "iso";
    this.embodiment = "rover";
    this.orbitAngle = 0.72;
    this.orbitPitch = 0.62;
    this.orbitDist = 6.2;
    this.isDragging = false;
    this.lastMouse = { x: 0, y: 0 };
    this.latestTarget = new THREE.Vector3(0, 0.2, 0);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.FogExp2(0xf5f2ea, 0.036);

    const w = canvas.clientWidth || 960;
    const h = canvas.clientHeight || 540;
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.05, 80);

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);

    this._setupLightsAndFloor();
    this._buildRoverRig();
    this._buildArmRig();
    this._buildDynamicOverlays();
    this._bindInteractions();

    this.setEmbodiment("rover");
    this._animate();
  }

  _setupLightsAndFloor() {
    const hemi = new THREE.HemisphereLight(0xffffff, 0xe7e2d8, 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xfffaf3, 1.15);
    key.position.set(4.5, 8.0, 4.0);
    this.scene.add(key);

    const rim = new THREE.DirectionalLight(0xd97757, 0.35);
    rim.position.set(-5.0, 3.0, -4.0);
    this.scene.add(rim);

    const gridMajor = new THREE.GridHelper(12, 24, 0xcbc4b8, 0xe5e0d6);
    gridMajor.position.y = 0.001;
    this.scene.add(gridMajor);

    const floorGeo = new THREE.PlaneGeometry(14, 14);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0xfaf9f5,
      roughness: 0.92,
      metalness: 0.05,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.002;
    this.scene.add(floor);
  }

  _buildRoverRig() {
    this.roverGroup = new THREE.Group();

    const bodyMat = new THREE.MeshStandardMaterial({ color: 0xd97757, roughness: 0.35, metalness: 0.35 });
    const deckMat = new THREE.MeshStandardMaterial({ color: 0x3f3d38, roughness: 0.45, metalness: 0.45 });
    const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1e1d1a, roughness: 0.85, metalness: 0.15 });
    const lidarMat = new THREE.MeshStandardMaterial({ color: 0x0284c7, emissive: 0x0369a1, emissiveIntensity: 0.4 });

    const chassis = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.12, 0.30), bodyMat);
    chassis.position.y = 0.13;
    this.roverGroup.add(chassis);

    const topPlate = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.04, 0.24), deckMat);
    topPlate.position.y = 0.21;
    this.roverGroup.add(topPlate);

    this.lidarHead = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.06, 0.08, 18), lidarMat);
    this.lidarHead.position.set(0.08, 0.27, 0);
    this.roverGroup.add(this.lidarHead);

    // Direction nose chevron
    const nose = new THREE.Mesh(
      new THREE.ConeGeometry(0.045, 0.11, 4),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    nose.rotation.z = -Math.PI / 2;
    nose.position.set(0.27, 0.14, 0);
    this.roverGroup.add(nose);

    this.roverWheels = [];
    const wheelGeo = new THREE.CylinderGeometry(0.075, 0.075, 0.055, 16);
    wheelGeo.rotateX(Math.PI / 2);
    const offsets = [
      [0.15, 0.075, 0.18],
      [0.15, 0.075, -0.18],
      [-0.15, 0.075, 0.18],
      [-0.15, 0.075, -0.18],
    ];
    for (const [wx, wy, wz] of offsets) {
      const w = new THREE.Mesh(wheelGeo, wheelMat);
      w.position.set(wx, wy, wz);
      this.roverGroup.add(w);
      this.roverWheels.push(w);
    }

    // Payload box visible during step disturbance
    this.roverPayload = new THREE.Mesh(
      new THREE.BoxGeometry(0.18, 0.12, 0.18),
      new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0x9a3412, emissiveIntensity: 0.45 })
    );
    this.roverPayload.position.set(-0.08, 0.29, 0);
    this.roverPayload.visible = false;
    this.roverGroup.add(this.roverPayload);

    this.scene.add(this.roverGroup);
  }

  _buildArmRig() {
    this.armGroup = new THREE.Group();
    const baseMat = new THREE.MeshStandardMaterial({ color: 0x222831, metalness: 0.7, roughness: 0.35 });
    const linkMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, metalness: 0.65, roughness: 0.3 });
    const jointMat = new THREE.MeshStandardMaterial({ color: 0xea580c, metalness: 0.5, roughness: 0.35 });

    const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.23, 0.28, 24), baseMat);
    pedestal.position.y = 0.14;
    this.armGroup.add(pedestal);

    // Link pivots matching kinematics (0.72, 0.58, 0.36)
    this.j1Pivot = new THREE.Group();
    this.j1Pivot.position.set(0, 0.28, 0);
    this.armGroup.add(this.j1Pivot);

    const j1Hub = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.14, 18), jointMat);
    j1Hub.rotation.x = Math.PI / 2;
    this.j1Pivot.add(j1Hub);

    const l1Mesh = new THREE.Mesh(new THREE.BoxGeometry(0.72, 0.075, 0.075), linkMat);
    l1Mesh.position.x = 0.36;
    this.j1Pivot.add(l1Mesh);

    this.j2Pivot = new THREE.Group();
    this.j2Pivot.position.set(0.72, 0, 0);
    this.j1Pivot.add(this.j2Pivot);

    const j2Hub = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, 0.12, 18), jointMat);
    j2Hub.rotation.x = Math.PI / 2;
    this.j2Pivot.add(j2Hub);

    const l2Mesh = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.06, 0.06), linkMat);
    l2Mesh.position.x = 0.29;
    this.j2Pivot.add(l2Mesh);

    this.j3Pivot = new THREE.Group();
    this.j3Pivot.position.set(0.58, 0, 0);
    this.j2Pivot.add(this.j3Pivot);

    const j3Hub = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.10, 16), jointMat);
    j3Hub.rotation.x = Math.PI / 2;
    this.j3Pivot.add(j3Hub);

    const l3Mesh = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.045, 0.045), linkMat);
    l3Mesh.position.x = 0.18;
    this.j3Pivot.add(l3Mesh);

    const eeTip = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 16, 16),
      new THREE.MeshStandardMaterial({ color: 0x0ea5e9, emissive: 0x0284c7, emissiveIntensity: 0.7 })
    );
    eeTip.position.set(0.36, 0, 0);
    this.j3Pivot.add(eeTip);

    this.armPayload = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.14, 0.14),
      new THREE.MeshStandardMaterial({ color: 0xf97316, emissive: 0x9a3412, emissiveIntensity: 0.45 })
    );
    this.armPayload.position.set(0.36, -0.10, 0);
    this.armPayload.visible = false;
    this.j3Pivot.add(this.armPayload);

    this.scene.add(this.armGroup);
  }

  _buildDynamicOverlays() {
    this.obstaclesGroup = new THREE.Group();
    this.scene.add(this.obstaclesGroup);

    // Reference path line (Terracotta Orange)
    this.refLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0xd97757, transparent: true, opacity: 0.85 })
    );
    this.scene.add(this.refLine);

    // Executed actual path breadcrumb line (Forest Teal)
    this.actualLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x0f766e, transparent: true, opacity: 0.95 })
    );
    this.scene.add(this.actualLine);

    // MPC Predicted future horizon ribbon (Cobalt Blue)
    this.horizonLine = new THREE.Line(
      new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: 0x0284c7 })
    );
    this.scene.add(this.horizonLine);

    // EKF 2-sigma uncertainty ring
    const ringGeo = new THREE.RingGeometry(0.92, 1.0, 40);
    ringGeo.rotateX(-Math.PI / 2);
    this.ekfRing = new THREE.Mesh(
      ringGeo,
      new THREE.MeshBasicMaterial({ color: 0x0284c7, side: THREE.DoubleSide, transparent: true, opacity: 0.72 })
    );
    this.scene.add(this.ekfRing);

    // Vision raw fix marker
    this.visionMarker = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.06, 0),
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, wireframe: true })
    );
    this.visionMarker.visible = false;
    this.scene.add(this.visionMarker);
  }

  _bindInteractions() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this.isDragging = true;
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("pointerup", () => {
      this.isDragging = false;
    });
    window.addEventListener("pointermove", (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastMouse.x;
      const dy = e.clientY - this.lastMouse.y;
      this.lastMouse = { x: e.clientX, y: e.clientY };
      this.orbitAngle -= dx * 0.008;
      this.orbitPitch = Math.max(0.18, Math.min(1.45, this.orbitPitch + dy * 0.007));
    });
    this.canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.orbitDist = Math.max(2.4, Math.min(11.0, this.orbitDist + e.deltaY * 0.004));
    }, { passive: false });

    const ro = new ResizeObserver(() => {
      const w = this.canvas.clientWidth;
      const h = this.canvas.clientHeight;
      if (w > 0 && h > 0) {
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h, false);
      }
    });
    ro.observe(this.canvas);
  }

  setCameraPreset(preset) {
    this.cameraMode = preset;
    if (preset === "top") {
      this.orbitPitch = 1.44;
      this.orbitAngle = this.embodiment === "arm" ? 0.0 : -Math.PI / 2;
      this.orbitDist = this.embodiment === "arm" ? 3.8 : 6.4;
    } else if (preset === "iso") {
      this.orbitPitch = 0.56;
      this.orbitAngle = this.embodiment === "arm" ? 0.25 : 0.72;
      this.orbitDist = this.embodiment === "arm" ? 3.5 : 5.8;
    } else if (preset === "follow") {
      this.orbitPitch = 0.44;
      this.orbitDist = 3.2;
    }
  }

  setEmbodiment(embodiment) {
    this.embodiment = embodiment;
    this.roverGroup.visible = embodiment === "rover";
    this.armGroup.visible = embodiment === "arm";
    this.ekfRing.visible = embodiment === "rover";
    if (embodiment === "arm") {
      this.latestTarget.set(0.7, 0.7, 0);
      this.orbitAngle = 0.15;
      this.orbitPitch = 0.25;
      this.orbitDist = 3.5;
    } else {
      this.latestTarget.set(0, 0.15, 0);
      this.orbitAngle = 0.72;
      this.orbitPitch = 0.62;
      this.orbitDist = 5.9;
    }
  }

  loadSceneMeta(embodiment, obstacles, refPath) {
    this.setEmbodiment(embodiment);

    while (this.obstaclesGroup.children.length > 0) {
      this.obstaclesGroup.remove(this.obstaclesGroup.children[0]);
    }

    const obsMat = new THREE.MeshStandardMaterial({
      color: 0xe11d48,
      transparent: true,
      opacity: 0.24,
      roughness: 0.4,
    });
    const wireMat = new THREE.MeshBasicMaterial({ color: 0xf43f5e, wireframe: true, transparent: true, opacity: 0.42 });

    for (const obs of obstacles || []) {
      if (embodiment === "rover") {
        const cyl = new THREE.Mesh(new THREE.CylinderGeometry(obs.r, obs.r, obs.h || 0.65, 24), obsMat);
        cyl.position.set(obs.x, (obs.h || 0.65) / 2, obs.y);
        this.obstaclesGroup.add(cyl);

        const wire = new THREE.Mesh(new THREE.CylinderGeometry(obs.r, obs.r, obs.h || 0.65, 16), wireMat);
        wire.position.copy(cyl.position);
        this.obstaclesGroup.add(wire);

        // Safety buffer ring
        const safeRing = new THREE.Mesh(
          new THREE.RingGeometry(obs.r + 0.34, obs.r + 0.37, 36).rotateX(-Math.PI / 2),
          new THREE.MeshBasicMaterial({ color: 0xfb7185, side: THREE.DoubleSide, transparent: true, opacity: 0.55 })
        );
        safeRing.position.set(obs.x, 0.012, obs.y);
        this.obstaclesGroup.add(safeRing);
      } else {
        const sph = new THREE.Mesh(new THREE.SphereGeometry(obs.r, 20, 16), obsMat);
        sph.position.set(obs.x, obs.z, 0);
        this.obstaclesGroup.add(sph);
        const wire = new THREE.Mesh(new THREE.SphereGeometry(obs.r + 0.04, 14, 12), wireMat);
        wire.position.copy(sph.position);
        this.obstaclesGroup.add(wire);
      }
    }

    if (refPath && refPath.length > 1) {
      const pts = refPath.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      this.refLine.geometry.dispose();
      this.refLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
    }

    this.actualHistory = [];
  }

  updateFrame(frame, frameIdx) {
    if (!frame) return;

    if (this.embodiment === "rover") {
      const [px, py, pz, yaw] = frame.true_pose;
      this.roverGroup.position.set(px, 0, pz);
      this.roverGroup.rotation.y = -yaw;
      this.roverPayload.visible = Boolean(frame.disturbance_active);
      this.lidarHead.rotation.y += 0.32;
      for (const w of this.roverWheels) {
        w.rotation.z -= (frame.v || 0.5) * 0.25;
      }

      const [ex, , ez] = frame.ekf_pose;
      const scale = Math.max(0.24, Math.min(0.85, Math.sqrt(frame.cov_trace || 0.05) * 1.4));
      this.ekfRing.position.set(ex, 0.02, ez);
      this.ekfRing.scale.set(scale, 1, scale);

      if (this.cameraMode === "follow") {
        this.latestTarget.lerp(new THREE.Vector3(px, 0.2, pz), 0.14);
      } else {
        this.latestTarget.set(0, 0.15, 0);
      }
    } else if (frame.q_true) {
      const [q1, q2, q3] = frame.q_true;
      this.j1Pivot.rotation.z = q1;
      this.j2Pivot.rotation.z = q2;
      this.j3Pivot.rotation.z = q3;
      this.armPayload.visible = Boolean(frame.disturbance_active);
      this.latestTarget.set(0.65, 0.65, 0);
    }

    if (frame.vision_pose) {
      this.visionMarker.visible = true;
      this.visionMarker.position.set(frame.vision_pose[0], frame.vision_pose[1] + 0.22, frame.vision_pose[2]);
    } else {
      this.visionMarker.visible = false;
    }

    if (frame.horizon && frame.horizon.length > 1) {
      const hPts = frame.horizon.map((p) => new THREE.Vector3(p[0], p[1] + 0.02, p[2]));
      this.horizonLine.geometry.dispose();
      this.horizonLine.geometry = new THREE.BufferGeometry().setFromPoints(hPts);
    }

    if (frameIdx === 0) {
      this.actualHistory = [];
    }
    this.actualHistory.push(new THREE.Vector3(frame.true_pose[0], frame.true_pose[1], frame.true_pose[2]));
    if (this.actualHistory.length > 220) {
      this.actualHistory.shift();
    }
    if (this.actualHistory.length > 1) {
      this.actualLine.geometry.dispose();
      this.actualLine.geometry = new THREE.BufferGeometry().setFromPoints(this.actualHistory);
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const r = this.orbitDist;
    const cx = this.latestTarget.x + r * Math.cos(this.orbitPitch) * Math.sin(this.orbitAngle);
    const cy = this.latestTarget.y + r * Math.sin(this.orbitPitch);
    const cz = this.latestTarget.z + r * Math.cos(this.orbitPitch) * Math.cos(this.orbitAngle);
    this.camera.position.set(cx, Math.max(0.25, cy), cz);
    this.camera.lookAt(this.latestTarget);
    this.renderer.render(this.scene, this.camera);
  }
}
