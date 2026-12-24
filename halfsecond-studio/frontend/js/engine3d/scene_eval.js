/**
 * Scene 4 — 3D Evaluation & Pareto Landscape Arena
 * Renders real HalfSecond/example/metrics.json & simulated_seeds.json data:
 *  - 9 policy monolith towers (No Replay -> Oracle -> Full Original 3w)
 *  - Floating translucent holographic glass Oracle Ceiling plane
 *  - GPU-instanced 10-seed accuracy terrain ribbon behind the bar city (seeds 42–51)
 */

import {
  createBeveledSlab,
  createPlane,
  createPolarRings,
  createRadarGridLines,
} from './geometry.js';
import { DampedSpring, hexToRgb } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

const ARENA_POLICIES = [
  { key: 'no_replay', label: 'NO REPLAY', color: '#64748b' },
  { key: 'random', label: 'RANDOM', color: '#7c8d94' },
  { key: 'least_confident', label: 'LEAST CONF', color: '#a78bfa' },
  { key: 'uncertain_damaged', label: 'UNC+DAMAGED', color: '#2dd4bf' },
  { key: 'largest_loss', label: 'LARGEST LOSS', color: '#38bdf8' },
  { key: 'loss_x_uncertainty', label: 'LOSS × UNC', color: '#f59e0b' },
  { key: 'learned', label: 'LEARNED', color: '#8ef4cf' },
  { key: 'oracle_optional', label: 'ORACLE', color: '#e2e8f0' },
  { key: 'all_three_original', label: 'FULL 3W', color: '#fb7185' },
];

export class EvalScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'evaluation';
    this.cameraPreset = { target: [0, 1.05, -0.4], yaw: 0.18, pitch: 0.24, distance: 23.2, orbitSpeed: 0.018 };

    this.grid = core.createLineMesh(createRadarGridLines(32, 32, [0.06, 0.25, 0.29], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([6.0, 10.5], 72, [0.14, 0.52, 0.50]));
    this.barMesh = core.createMesh(createBeveledSlab(0.98, 1.0, 0.98, 0.06));
    this.ceilingMesh = core.createMesh(createPlane(13.2, 2.8, 1, 1));
    this.seedBatch = core.createInstancedBoxes(120);

    this.mode = 'forced';
    this.meta = null;
    this.seeds = null;
    this.heights = ARENA_POLICIES.map(() => new DampedSpring(1.0, 75, 13));
    this.oracleY = new DampedSpring(4.0, 75, 13);
    this.labels = [];
    this.ceilingLabel = core.createTextTexture('ev_ceil', 'ORACLE UPPER BOUND', {
      width: 380,
      height: 76,
      fontSize: 26,
      accent: '#e2e8f0',
      bg: 'rgba(10, 24, 34, 0.80)',
    });
    this._syncTargets();
  }

  setData(meta, seeds, mode = 'forced') {
    this.meta = meta;
    this.seeds = seeds;
    this.mode = mode;
    this._syncTargets();
  }

  _syncTargets() {
    const m = this.meta;
    const baseY = -1.6;
    const heightScale = 7.4;

    this.labels = ARENA_POLICIES.map((p, i) => {
      let val = 0.5;
      if (m) {
        if (p.key === 'no_replay') val = m.before;
        else if (p.key === 'oracle_optional') val = m.oracle_optional;
        else if (p.key === 'all_three_original') val = m.all_three_original;
        else val = m[this.mode]?.[p.key]?.exact_match ?? m.before;
      }
      this.heights[i].setTarget(Math.max(0.25, val * heightScale));
      return this.core.createTextTexture(`ev_lbl_${p.key}`, `${(val * 100).toFixed(1)}%`, {
        width: 240,
        height: 92,
        fontSize: 38,
        subtext: p.label,
        subFontSize: 17,
        accent: p.color,
        bg: 'rgba(6, 18, 26, 0.86)',
      });
    });

    const oracleVal = m ? m.oracle_optional : 0.69;
    this.oracleY.setTarget(baseY + oracleVal * heightScale);

    // Populate 3D multi-seed terrain (10 seeds × 6 policies) behind main bars
    const b = this.seedBatch;
    let idx = 0;
    const seedList = this.seeds?.seeds || [];
    const polKeys = ['random', 'least_confident', 'uncertain_damaged', 'largest_loss', 'loss_x_uncertainty', 'learned'];
    seedList.forEach((s, si) => {
      polKeys.forEach((pk, pi) => {
        const val = s[pk] ?? 0.5;
        const h = Math.max(0.2, val * 4.4);
        const x = (si - (seedList.length - 1) * 0.5) * 1.15;
        const z = -3.4 - pi * 0.72;
        b.instPos[idx * 3] = x;
        b.instPos[idx * 3 + 1] = -1.6 + h * 0.5;
        b.instPos[idx * 3 + 2] = z;
        b.instScale[idx * 3] = 0.72;
        b.instScale[idx * 3 + 1] = h;
        b.instScale[idx * 3 + 2] = 0.42;
        const c = hexToRgb(pk === 'learned' ? '#8ef4cf' : pk === 'loss_x_uncertainty' ? '#f59e0b' : '#287a94');
        b.instColor[idx * 4] = c[0];
        b.instColor[idx * 4 + 1] = c[1];
        b.instColor[idx * 4 + 2] = c[2];
        b.instColor[idx * 4 + 3] = pk === 'learned' ? 0.78 : 0.25;
        idx++;
      });
    });
    this.core.uploadInstancedBoxes(b, idx);
  }

  update(dt) {
    for (let i = 0; i < this.heights.length; i++) this.heights[i].step(dt);
    this.oracleY.step(dt);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.26, [0.02, 0.68, 0.58]);

    const floorMat = buildTRS([0, -1.62, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.28, 36.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.36, 32.0, floorMat);

    // 10-seed 3D landscape ribbon behind main towers
    core.drawInstancedBoxes(this.seedBatch, vp, camera.eye, lights.keyDir, timeSec);

    // 9 main policy towers
    ARENA_POLICIES.forEach((p, i) => {
      const x = (i - (ARENA_POLICIES.length - 1) * 0.5) * 1.45;
      const h = this.heights[i].value;
      const rgb = hexToRgb(p.color);
      const isHero = p.key === 'learned' || p.key === 'loss_x_uncertainty';
      const m = buildTRS([x, -1.6 + h * 0.5, 1.35], [0, 0, 0], [1, h, 1]);
      core.drawPbrMesh(this.barMesh, m, vp, camera.eye, {
        color: rgb,
        emissive: rgb,
        emissiveStrength: isHero ? 0.22 : 0.08,
        metallic: 0.62,
        roughness: 0.24,
        gridStrength: 0.04,
        rimColor: rgb,
        rimStrength: isHero ? 0.92 : 0.46,
        highlight: p.key === 'learned' ? 0.45 + 0.25 * Math.sin(timeSec * 2.5) : 0,
      }, lights, timeSec);

      if (this.labels[i]) {
        core.drawBillboard(this.labels[i], [x, -1.6 + h + 0.56, 1.65], 1.36, 0.52, vp, camera.right, camera.up, 0.98);
      }
    });

    // Translucent holographic Oracle ceiling plane (recessed slightly so bar labels stay razor-sharp)
    const cy = this.oracleY.value;
    const cMat = buildTRS([0, cy, 0.55], [-Math.PI * 0.5, 0, 0], [1, 1, 1]);
    core.drawGlassLens(this.ceilingMesh, cMat, vp, camera.eye, [0.85, 0.96, 1.0], timeSec, 0.08, 0.3);
    core.drawBillboard(this.ceilingLabel, [0.0, cy + 1.55, 0.1], 3.3, 0.58, vp, camera.right, camera.up, 0.96);
  }

  handlePick() {}
}
