/**
 * HalfSecond Studio — Shared Procedural 3D Visual FX Helpers
 * Provides expanding holographic shockwave rings, acoustic radar beacons,
 * volumetric focus cones, and floating coordinate crosshair glyphs.
 */

import { createCylinder, createLineSegments, createTorus } from './geometry.js';
import { clamp, easeOutExpo, Vec3 } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

export class ShockwaveManager {
  constructor(core, maxWaves = 8) {
    this.core = core;
    this.maxWaves = maxWaves;
    this.ringMesh = core.createMesh(createTorus(1.0, 0.042, 10, 64));
    this.waves = [];
  }

  trigger(origin, color = [0.56, 0.96, 0.81], maxRadius = 6.5, durationSec = 1.05) {
    if (this.waves.length >= this.maxWaves) {
      this.waves.shift();
    }
    this.waves.push({
      origin: Vec3.clone(origin),
      color,
      maxRadius,
      durationSec,
      elapsed: 0,
    });
  }

  update(dt) {
    for (let i = this.waves.length - 1; i >= 0; i--) {
      const w = this.waves[i];
      w.elapsed += dt;
      if (w.elapsed >= w.durationSec) {
        this.waves.splice(i, 1);
      }
    }
  }

  render(camera, timeSec) {
    if (!this.waves.length) return;
    const core = this.core;
    const vp = camera.viewProjMat;
    for (const w of this.waves) {
      const p = clamp(w.elapsed / Math.max(w.durationSec, 0.01), 0, 1);
      const r = 0.25 + easeOutExpo(p) * w.maxRadius;
      const alpha = (1 - p) * (1 - p) * 0.72;
      const mat = buildTRS(w.origin, [Math.PI * 0.5, 0, 0], [r, r, 1.0]);
      core.drawGlassLens(this.ringMesh, mat, vp, camera.eye, w.color, timeSec, alpha, 1.0 - p);
    }
  }
}

export class SonarFloorPulse {
  constructor(core, baseY = -2.1) {
    this.core = core;
    this.baseY = baseY;
    this.torus = core.createMesh(createTorus(1.0, 0.02, 8, 96));
    this.coneMesh = core.createMesh(createCylinder(0.06, 1.35, 3.6, 24));
  }

  renderRings(camera, timeSec, color = [0.06, 0.65, 0.62], count = 3) {
    const vp = camera.viewProjMat;
    for (let i = 0; i < count; i++) {
      const phase = ((timeSec * 0.22 + i / count) % 1);
      const r = 1.6 + phase * 14.5;
      const op = (1 - phase) * 0.16;
      const m = buildTRS([0, this.baseY, 0], [Math.PI * 0.5, 0, 0], [r, r, 1]);
      this.core.drawGlassLens(this.torus, m, vp, camera.eye, color, timeSec, op, phase);
    }
  }

  renderSpotlightCone(camera, targetX, targetZ, timeSec, color = [0.56, 0.96, 0.81], opacity = 0.10) {
    const m = buildTRS([targetX, 0.9, targetZ], [0, 0, 0], [1, 1, 1]);
    this.core.drawGlassLens(this.coneMesh, m, camera.viewProjMat, camera.eye, color, timeSec, opacity, 0.5 + 0.5 * Math.sin(timeSec * 2));
  }
}

/** Build crisp 3D axis reticle lines hovering at target coordinates. */
export function buildReticleMesh(core, size = 0.7, color = [0.56, 0.96, 0.81]) {
  const s = size;
  return core.createLineMesh(
    createLineSegments([
      { a: [-s, 0, 0], b: [-s * 0.35, 0, 0], color },
      { a: [s * 0.35, 0, 0], b: [s, 0, 0], color },
      { a: [0, -s, 0], b: [0, -s * 0.35, 0], color },
      { a: [0, s * 0.35, 0], b: [0, s, 0], color },
      { a: [0, 0, -s], b: [0, 0, -s * 0.35], color },
      { a: [0, 0, s * 0.35], b: [0, 0, s], color },
    ]),
  );
}

/** Reusable floating orbital telemetry beacon trio giving deep parallax depth. */
export class AmbientBeaconRig {
  constructor(core) {
    this.core = core;
    this.beacons = [
      { radius: 11.4, speed: 0.16, y: 2.8, phase: 0.4, color: [0.56, 0.96, 0.81] },
      { radius: 13.0, speed: -0.11, y: 4.1, phase: 2.3, color: [0.22, 0.74, 0.97] },
      { radius: 10.6, speed: 0.19, y: -0.6, phase: 4.2, color: [0.96, 0.62, 0.08] },
    ];
    this.ring = core.createMesh(createTorus(0.32, 0.03, 10, 32));
    this.reticle = buildReticleMesh(core, 0.55, [0.56, 0.96, 0.81]);
  }

  render(camera, timeSec) {
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    for (const b of this.beacons) {
      const a = timeSec * b.speed + b.phase;
      const x = Math.cos(a) * b.radius;
      const z = Math.sin(a) * b.radius;
      const y = b.y + Math.sin(timeSec * 0.9 + b.phase) * 0.38;
      const m = buildTRS([x, y, z], [timeSec * 0.9, timeSec * 0.6, 0], [1, 1, 1]);
      this.core.drawPbrMesh(this.ring, m, vp, camera.eye, {
        color: b.color,
        emissive: b.color,
        emissiveStrength: 0.82,
        metallic: 0.85,
        roughness: 0.18,
      }, lights, timeSec);
      this.core.drawLines(this.reticle, vp, camera.eye, 0.45, 36, m);
    }
  }
}
