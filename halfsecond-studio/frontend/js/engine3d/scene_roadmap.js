/**
 * Scene 6 — 8-Week Build Helix & 17-Node Research Constellation
 * Ascending helical milestone monument (Weeks 1–8 with Week 1 Early-Exit Gate ring)
 * surrounded by a glowing 3D constellation of all 17 PDF references grouped by cluster.
 */

import {
  createBezierTube,
  createLineSegments,
  createOctaCrystal,
  createPolarRings,
  createRadarGridLines,
  createSphere,
  createTorus,
} from './geometry.js';
import { hexToRgb, Vec3 } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

const CLUSTER_COLORS = {
  hiring: '#a78bfa',
  problem: '#f59e0b',
  prior_work: '#ff5a67',
  stack: '#38bdf8',
};

export class RoadmapScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'roadmap';
    this.cameraPreset = { target: [0, 0.8, 0], yaw: -0.32, pitch: 0.22, distance: 20.5, orbitSpeed: 0.036 };

    this.grid = core.createLineMesh(createRadarGridLines(34, 34, [0.06, 0.24, 0.29], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([4.8, 9.2, 13.0], 72, [0.14, 0.48, 0.52]));
    this.weekOrb = core.createMesh(createSphere(0.46, 20, 14));
    this.gateRing = core.createMesh(createTorus(0.95, 0.055, 12, 48));
    this.refNode = core.createMesh(createOctaCrystal(0.28, 0.56));

    this.weeks = [];
    this.refs = [];
    this.weekLabels = [];
    this.refLabels = [];
    this.helixArcs = [];
    this.constellationLines = null;
    this.completedSet = new Set();

    this._buildDefaultHelix();
  }

  _buildDefaultHelix() {
    this.weeks = [];
    for (let i = 0; i < 8; i++) {
      const angle = (i / 8) * Math.PI * 1.85 - 0.8;
      const r = 3.2;
      const y = -1.6 + i * 0.66;
      const pos = Vec3.create(Math.cos(angle) * r, y, Math.sin(angle) * r);
      this.weeks.push({ week: i + 1, pos });
      this.weekLabels.push(
        this.core.createTextTexture(`rm_w_${i + 1}`, `W${i + 1}`, {
          width: 140,
          height: 82,
          fontSize: 38,
          accent: i === 0 ? '#f59e0b' : '#8ef4cf',
          bg: 'rgba(6, 18, 26, 0.88)',
        }),
      );
    }

    this.helixArcs = [];
    for (let i = 0; i < 7; i++) {
      const a = this.weeks[i].pos;
      const b = this.weeks[i + 1].pos;
      const mid1 = Vec3.create(a[0] * 1.15, (a[1] + b[1]) * 0.5, a[2] * 1.15);
      const mid2 = Vec3.create(b[0] * 1.15, (a[1] + b[1]) * 0.5, b[2] * 1.15);
      this.helixArcs.push(this.core.createMesh(createBezierTube(a, mid1, mid2, b, 0.04, 24, 6)));
    }
  }

  setData(references = [], completedWeeks = new Set()) {
    this.completedSet = completedWeeks;
    this.refs = [];
    this.refLabels = [];
    const lines = [];
    const clusters = ['hiring', 'problem', 'prior_work', 'stack'];

    references.forEach((ref, i) => {
      const cIdx = Math.max(0, clusters.indexOf(ref.cluster));
      const baseAngle = (cIdx / 4) * Math.PI * 2 + 0.4;
      const spread = ((i % 5) - 2) * 0.24;
      const radius = 7.4 + (i % 2) * 1.5;
      const y = -0.5 + (cIdx - 1.5) * 0.9 + Math.sin(i * 1.7) * 1.25;
      const pos = Vec3.create(Math.cos(baseAngle + spread) * radius, y, Math.sin(baseAngle + spread) * radius);
      const col = hexToRgb(CLUSTER_COLORS[ref.cluster] || '#38bdf8');
      this.refs.push({ ...ref, pos, color: col });
      this.refLabels.push(
        this.core.createTextTexture(`ref_${ref.id}`, `[${ref.id}] ${ref.short}`, {
          width: 280,
          height: 70,
          fontSize: 22,
          accent: CLUSTER_COLORS[ref.cluster] || '#38bdf8',
          bg: 'rgba(6, 18, 26, 0.80)',
        }),
      );
      // Link to matching week milestone visually
      const targetW = this.weeks[Math.min(7, ref.id % 8)];
      lines.push({ a: pos, b: targetW.pos, color: [col[0] * 0.55, col[1] * 0.55, col[2] * 0.55] });
    });

    if (lines.length) {
      this.constellationLines = this.core.createLineMesh(createLineSegments(lines));
    }
  }

  update() {}

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.24, [0.06, 0.52, 0.62]);

    const floorMat = buildTRS([0, -2.35, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.28, 38.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.36, 36.0, floorMat);

    // Ascending helix connecting tubes
    this.helixArcs.forEach((arc, i) => {
      const done = this.completedSet.has(i + 1);
      core.drawArcBeam(
        arc,
        vp,
        done ? [0.56, 0.96, 0.81] : [0.22, 0.74, 0.97],
        timeSec,
        0.55,
        done ? 1.4 : 0.7,
        0.82,
      );
    });

    // 8 Week milestone orbs
    this.weeks.forEach((w, i) => {
      const done = this.completedSet.has(w.week);
      const isGate = w.week === 1;
      const y = w.pos[1] + Math.sin(timeSec * 1.2 + i) * 0.08;
      const col = done ? [0.56, 0.96, 0.81] : isGate ? [0.96, 0.56, 0.08] : [0.22, 0.74, 0.97];
      core.drawPbrMesh(this.weekOrb, buildTRS([w.pos[0], y, w.pos[2]], [0, 0, 0], [1, 1, 1]), vp, camera.eye, {
        color: col,
        emissive: col,
        emissiveStrength: isGate || done ? 0.85 : 0.35,
        metallic: 0.7,
        roughness: 0.2,
      }, lights, timeSec);

      if (isGate) {
        core.drawPbrMesh(this.gateRing, buildTRS([w.pos[0], y, w.pos[2]], [timeSec * 0.7, Math.PI * 0.3, 0], [1, 1, 1]), vp, camera.eye, {
          color: [0.96, 0.56, 0.08], emissive: [0.96, 0.56, 0.08], emissiveStrength: 0.9, metallic: 0.9, roughness: 0.16,
        }, lights, timeSec);
      }
      core.drawBillboard(this.weekLabels[i], [w.pos[0], y + 0.85, w.pos[2]], 1.05, 0.62, vp, camera.right, camera.up, 0.98);
    });

    // Constellation filament links
    if (this.constellationLines) {
      core.drawLines(this.constellationLines, vp, camera.eye, 0.28, 36.0);
    }

    // 17 research citation crystals
    this.refs.forEach((r, i) => {
      const y = r.pos[1] + Math.sin(timeSec * 0.9 + i * 0.8) * 0.16;
      const m = buildTRS([r.pos[0], y, r.pos[2]], [0, timeSec * 0.8 + i, 0], [1, 1, 1]);
      core.drawPbrMesh(this.refNode, m, vp, camera.eye, {
        color: r.color,
        emissive: r.color,
        emissiveStrength: 0.62,
        metallic: 0.65,
        roughness: 0.22,
      }, lights, timeSec);
      core.drawBillboard(this.refLabels[i], [r.pos[0], y + 0.56, r.pos[2]], 1.78, 0.44, vp, camera.right, camera.up, 0.88);
    });
  }

  handlePick() {}
}
