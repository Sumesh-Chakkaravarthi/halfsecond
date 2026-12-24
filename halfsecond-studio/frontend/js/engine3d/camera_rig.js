/**
 * HalfSecond Studio — Spring-Damped Cinematic Camera Rig
 * Supports orbit/pan/zoom pointer controls, inertial damping, preset shot
 * transitions, subtle breathing parallax, micro screen-shake, and raycasting.
 */

import { clamp, DampedSpring, DampedSpring3, Mat4, Vec3 } from './math.js';

export class CameraRig {
  constructor(canvas) {
    this.canvas = canvas;
    this.target = new DampedSpring3(0, 0.4, 0, 95, 16);
    this.yaw = new DampedSpring(0.0, 90, 16);
    this.pitch = new DampedSpring(0.24, 90, 16);
    this.distance = new DampedSpring(15.5, 90, 16);
    this.fov = 44 * (Math.PI / 180);
    this.near = 0.15;
    this.far = 140.0;

    this.autoOrbit = true;
    this.autoOrbitSpeed = 0.055;
    this.orbitMode = 'spin'; // 'spin' | 'sway'
    this.baseYaw = 0.0;
    this.swayAmp = 0.18;
    this.minDistance = 5.5;
    this.maxDistance = 38.0;
    this.minPitch = -0.35;
    this.maxPitch = 1.28;

    this.eye = Vec3.create(0, 4, 15);
    this.right = Vec3.create(1, 0, 0);
    this.up = Vec3.create(0, 1, 0);
    this.forward = Vec3.create(0, 0, -1);
    this.viewMat = Mat4.create();
    this.projMat = Mat4.create();
    this.viewProjMat = Mat4.create();
    this.invViewProjMat = Mat4.create();

    this.mouseNorm = [0.5, 0.5];
    this.parallaxX = 0;
    this.parallaxY = 0;
    this.shakeAmp = 0;
    this.dragging = false;
    this.dragMoved = false;
    this.lastX = 0;
    this.lastY = 0;
    this.userInteractedAt = 0;
    this.isPanning = false;
    this.lastPinchDist = null;
    this.onTap = null;

    this._bindEvents();
  }

  _bindEvents() {
    const el = this.canvas;

    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.button !== 2) return;
      this.dragging = true;
      this.dragMoved = false;
      this.isPanning = e.button === 2 || e.shiftKey;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.userInteractedAt = performance.now();
    });

    window.addEventListener('pointermove', (e) => {
      const rect = el.getBoundingClientRect();
      this.mouseNorm[0] = clamp((e.clientX - rect.left) / Math.max(rect.width, 1), 0, 1);
      this.mouseNorm[1] = clamp(1 - (e.clientY - rect.top) / Math.max(rect.height, 1), 0, 1);

      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      if (Math.abs(dx) + Math.abs(dy) > 2) this.dragMoved = true;

      if (this.isPanning) {
        const panScale = this.distance.value * 0.0014;
        this.target.x.setTarget(this.target.x.target - this.right[0] * dx * panScale + this.up[0] * dy * panScale);
        this.target.y.setTarget(this.target.y.target - this.right[1] * dx * panScale + this.up[1] * dy * panScale);
        this.target.z.setTarget(this.target.z.target - this.right[2] * dx * panScale + this.up[2] * dy * panScale);
      } else {
        this.yaw.setTarget(this.yaw.target - dx * 0.0062);
        this.pitch.setTarget(clamp(this.pitch.target + dy * 0.0052, this.minPitch, this.maxPitch));
      }
      this.userInteractedAt = performance.now();
    });

    window.addEventListener('pointerup', (e) => {
      if (this.dragging && !this.dragMoved && e.target === el && this.onTap) {
        const rect = el.getBoundingClientRect();
        this.onTap(e.clientX - rect.left, e.clientY - rect.top);
      }
      this.dragging = false;
      this.isPanning = false;
    });

    el.addEventListener('contextmenu', (e) => e.preventDefault());

    el.addEventListener(
      'wheel',
      (e) => {
        if (!e.ctrlKey && e.target !== el) return;
        // Let page scroll naturally unless pointer is directly manipulating canvas with alt/ctrl or standalone viewport
        if (Math.abs(e.deltaY) < 0.1) return;
        e.preventDefault();
        const nextDist = this.distance.target * (1 + clamp(e.deltaY, -120, 120) * 0.0014);
        this.distance.setTarget(clamp(nextDist, this.minDistance, this.maxDistance));
        this.userInteractedAt = performance.now();
      },
      { passive: false },
    );

    el.addEventListener(
      'touchmove',
      (e) => {
        if (e.touches.length === 2) {
          const dx = e.touches[0].clientX - e.touches[1].clientX;
          const dy = e.touches[0].clientY - e.touches[1].clientY;
          const d = Math.hypot(dx, dy);
          if (this.lastPinchDist !== null) {
            const ratio = this.lastPinchDist / Math.max(d, 10);
            this.distance.setTarget(clamp(this.distance.target * ratio, this.minDistance, this.maxDistance));
          }
          this.lastPinchDist = d;
        }
      },
      { passive: true },
    );
    el.addEventListener('touchend', () => {
      this.lastPinchDist = null;
    });
  }

  setPreset(preset, snap = false) {
    const t = preset.target || [0, 0.4, 0];
    const yaw = preset.yaw ?? 0;
    const pitch = preset.pitch ?? 0.24;
    const dist = preset.distance ?? 15;
    if (snap) {
      this.target.snap(t);
      this.yaw.snap(yaw);
      this.pitch.snap(pitch);
      this.distance.snap(dist);
    } else {
      this.target.setTarget(t);
      this.yaw.setTarget(yaw);
      this.pitch.setTarget(pitch);
      this.distance.setTarget(dist);
    }
    this.autoOrbitSpeed = preset.orbitSpeed ?? 0.055;
    this.orbitMode = preset.orbitMode || 'spin';
    this.baseYaw = yaw;
    this.swayAmp = preset.swayAmp ?? 0.16;
  }

  shake(amount = 0.25) {
    this.shakeAmp = Math.min(0.6, this.shakeAmp + amount);
  }

  update(dt, timeSec, aspect) {
    const idleMs = performance.now() - this.userInteractedAt;
    if (this.autoOrbit && !this.dragging && idleMs > 2800) {
      if (this.orbitMode === 'sway') {
        this.yaw.setTarget(this.baseYaw + Math.sin(timeSec * this.autoOrbitSpeed * 5.0) * this.swayAmp);
      } else {
        this.yaw.setTarget(this.yaw.target + this.autoOrbitSpeed * dt);
      }
    }

    const yawVal = this.yaw.step(dt);
    const pitchVal = clamp(this.pitch.step(dt), this.minPitch, this.maxPitch);
    const baseDist = clamp(this.distance.step(dt), this.minDistance, this.maxDistance);
    // Aspect-aware auto-framing: gracefully pull back on square/narrow screens so
    // outer 3D monoliths never clip behind sidebars or viewport edges.
    const aspectScale = aspect < 1.55 ? clamp(1.55 / Math.max(aspect, 0.72), 1.0, 1.72) : 1.0;
    const distVal = clamp(baseDist * aspectScale, this.minDistance, this.maxDistance * 1.65);
    const tgt = this.target.step(dt);

    // Gentle cursor-coupled parallax
    this.parallaxX += ((this.mouseNorm[0] - 0.5) * 0.7 - this.parallaxX) * Math.min(1, dt * 4);
    this.parallaxY += ((this.mouseNorm[1] - 0.5) * 0.45 - this.parallaxY) * Math.min(1, dt * 4);

    // Subtle micro breathing motion
    const breathY = Math.sin(timeSec * 0.55) * 0.11;

    // Decay impact shake
    let sx = 0, sy = 0;
    if (this.shakeAmp > 0.002) {
      sx = (Math.sin(timeSec * 67) * 0.6 + Math.cos(timeSec * 41) * 0.4) * this.shakeAmp;
      sy = (Math.cos(timeSec * 53) * 0.6 + Math.sin(timeSec * 37) * 0.4) * this.shakeAmp;
      this.shakeAmp *= Math.exp(-dt * 8.5);
    } else {
      this.shakeAmp = 0;
    }

    const cp = Math.cos(pitchVal);
    const sp = Math.sin(pitchVal);
    const syaw = Math.sin(yawVal + this.parallaxX * 0.18);
    const cyaw = Math.cos(yawVal + this.parallaxX * 0.18);

    this.eye[0] = tgt[0] + distVal * cp * syaw + sx;
    this.eye[1] = tgt[1] + distVal * sp + breathY + this.parallaxY * 0.55 + sy;
    this.eye[2] = tgt[2] + distVal * cp * cyaw;

    Mat4.lookAt(this.viewMat, this.eye, tgt, [0, 1, 0]);
    Mat4.perspective(this.projMat, this.fov, Math.max(aspect, 0.25), this.near, this.far);
    Mat4.multiply(this.viewProjMat, this.projMat, this.viewMat);
    Mat4.invert(this.invViewProjMat, this.viewProjMat);

    // Extract orthonormal camera basis vectors for billboard quads
    this.right[0] = this.viewMat[0];
    this.right[1] = this.viewMat[4];
    this.right[2] = this.viewMat[8];
    this.up[0] = this.viewMat[1];
    this.up[1] = this.viewMat[5];
    this.up[2] = this.viewMat[9];
    this.forward[0] = -this.viewMat[2];
    this.forward[1] = -this.viewMat[6];
    this.forward[2] = -this.viewMat[10];
  }

  screenToRay(localX, localY, width, height) {
    const nx = (localX / Math.max(width, 1)) * 2 - 1;
    const ny = 1 - (localY / Math.max(height, 1)) * 2;
    const nearPt = Vec3.transformMat4(Vec3.create(), [nx, ny, -1], this.invViewProjMat);
    const farPt = Vec3.transformMat4(Vec3.create(), [nx, ny, 1], this.invViewProjMat);
    const dir = Vec3.normalize(Vec3.create(), Vec3.sub(Vec3.create(), farPt, nearPt));
    return { origin: nearPt, dir };
  }
}
