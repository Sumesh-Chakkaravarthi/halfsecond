/**
 * Scene 3 — PyTorch QueryConditionedTemporalTransformer 3D Cutaway
 * Visualizes all 4 Blueprint page 6 stages:
 *   01 / Frozen Wav2Vec2-Base-960h + Loss Flags slab
 *   02 / 128-D projection + rotating Query-Type crystal + 2-layer × 4-head
 *        Temporal Transformer with LIVE animated 3D cubic-Bezier attention arcs
 *   03 / GPU-instanced 500 ms candidate window pooler bars (every 100 ms stride)
 *   04 / 3-class signed-gain output monoliths: P(harm), P(0), P(repair) + gate
 */

import {
  createBeveledSlab,
  createBezierTube,
  createOctaCrystal,
  createPolarRings,
  createRadarGridLines,
  createTorus,
} from './geometry.js';
import { DampedSpring, Vec3 } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

export class TransformerScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'architecture';
    this.cameraPreset = { target: [0.2, 0.85, 0], yaw: -0.18, pitch: 0.22, distance: 23.8, orbitSpeed: 0.018 };

    this.grid = core.createLineMesh(createRadarGridLines(32, 32, [0.06, 0.24, 0.30], [0.22, 0.65, 0.85]));
    this.rings = core.createLineMesh(createPolarRings([5.5, 9.5], 72, [0.16, 0.44, 0.62]));
    this.stageSlab = core.createMesh(createBeveledSlab(1.1, 3.2, 4.4, 0.08));
    this.thinSlab = core.createMesh(createBeveledSlab(0.45, 2.8, 4.0, 0.05));
    this.queryCrystal = core.createMesh(createOctaCrystal(0.68, 1.3));
    this.queryRing = core.createMesh(createTorus(1.12, 0.038, 12, 48));
    this.barBatch = core.createInstancedBoxes(240);
    this.outPillar = core.createMesh(createBeveledSlab(0.78, 1.0, 0.78, 0.06));

    this.activeLayer = 0;
    this.activeHead = 0;
    this.queryField = 'boxes';
    this.inspection = null;
    this.attentionArcs = [];
    this.tokenPositions = [];
    this.pHarmSpring = new DampedSpring(0.08, 80, 14);
    this.pNeuSpring = new DampedSpring(0.24, 80, 14);
    this.pRepSpring = new DampedSpring(0.68, 80, 14);

    // Build 12 anchor positions spanning Z inside Layer 1 & Layer 2 columns
    for (let i = 0; i < 12; i++) {
      const z = ((i / 11) - 0.5) * 4.2;
      this.tokenPositions.push(Vec3.create(-1.3, 0.8 + Math.sin(i * 0.7) * 0.35, z));
    }

    this.labels = {
      enc: core.createTextTexture('tx_enc', '01 · ENCODE', { width: 320, height: 92, fontSize: 30, subtext: 'WAV2VEC2 + LOSS MASK', subFontSize: 16, accent: '#38bdf8' }),
      cond: core.createTextTexture('tx_cond', '02 · TRANSFORMER', { width: 360, height: 92, fontSize: 28, subtext: '2L × 4H · 128-D', subFontSize: 16, accent: '#a78bfa' }),
      pool: core.createTextTexture('tx_pool', '03 · 500 ms POOL', { width: 340, height: 92, fontSize: 28, subtext: '100 ms STRIDE SCORES', subFontSize: 16, accent: '#8ef4cf' }),
      out: core.createTextTexture('tx_out', '04 · SIGNED HEAD', { width: 340, height: 92, fontSize: 28, subtext: 'P(REPAIR) − P(HARM)', subFontSize: 16, accent: '#f59e0b' }),
      qBoxes: core.createTextTexture('tx_q_b', 'QUERY: BOXES', { width: 290, height: 76, fontSize: 26, accent: '#8ef4cf' }),
      qGate: core.createTextTexture('tx_q_g', 'QUERY: GATE', { width: 290, height: 76, fontSize: 26, accent: '#f59e0b' }),
      clsH: core.createTextTexture('tx_ch', 'P(HARM)', { width: 220, height: 70, fontSize: 26, accent: '#ff5a67' }),
      clsN: core.createTextTexture('tx_cn', 'P(0)', { width: 220, height: 70, fontSize: 26, accent: '#93b0b8' }),
      clsR: core.createTextTexture('tx_cr', 'P(REPAIR)', { width: 220, height: 70, fontSize: 26, accent: '#8ef4cf' }),
    };

    this._rebuildDefaultArcs();
  }

  _rebuildDefaultArcs() {
    this.attentionArcs = [];
    const n = 12;
    const flat = this.inspection?.attention_layers?.[this.activeLayer]?.[this.activeHead] || null;

    // Pick strongest 22 cross-token attention pairs so 3D view stays crisp & readable
    const pairs = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const w = flat ? flat[i * n + j] : (Math.abs(i - j) === 2 || Math.abs(i - j) === 5 ? 0.25 : 0.04);
        pairs.push({ i, j, w });
      }
    }
    pairs.sort((a, b) => b.w - a.w);
    const top = pairs.slice(0, 22);
    const maxW = Math.max(0.05, top[0]?.w || 0.25);

    for (const { i, j, w } of top) {
      const z0 = ((i / (n - 1)) - 0.5) * 3.85;
      const z1 = ((j / (n - 1)) - 0.5) * 3.85;
      const arch = 0.9 + (Math.abs(i - j) / n) * 2.6;
      const xStart = -2.2 + this.activeLayer * 2.1;
      const xEnd = -0.3 + this.activeLayer * 2.1;
      const p0 = Vec3.create(xStart, 0.25 + (i % 3) * 0.45, z0);
      const p3 = Vec3.create(xEnd, 0.25 + (j % 3) * 0.45, z1);
      const p1 = Vec3.create((xStart + xEnd) * 0.5 - 0.4, arch, z0 * 0.7 + z1 * 0.3);
      const p2 = Vec3.create((xStart + xEnd) * 0.5 + 0.4, arch, z0 * 0.3 + z1 * 0.7);
      const normW = Math.min(1, w / maxW);
      this.attentionArcs.push({
        mesh: this.core.createMesh(createBezierTube(p0, p1, p2, p3, 0.016 + normW * 0.028, 28, 6)),
        weight: normW,
      });
    }
  }

  setInspection(data, layerIdx = 0, headIdx = 0) {
    this.inspection = data;
    this.activeLayer = layerIdx;
    this.activeHead = headIdx;
    this.queryField = data?.query_field || 'boxes';
    if (data && data.windows && data.windows.length) {
      const idx = Math.max(0, data.chosen_window_index >= 0 ? data.chosen_window_index : 0);
      const w = data.windows[idx];
      this.pHarmSpring.setTarget(w.p_harm);
      this.pNeuSpring.setTarget(w.p_neutral);
      this.pRepSpring.setTarget(w.p_repair);
      this.particles.emitBurst(
        [5.7, 0.6, 0],
        this.queryField === 'boxes' ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.08],
        50,
        2.8,
        1.1,
        5.5,
      );
    }
    this._rebuildDefaultArcs();
  }

  update(dt, timeSec) {
    this.pHarmSpring.step(dt);
    this.pNeuSpring.step(dt);
    this.pRepSpring.step(dt);

    // Populate instanced candidate window score bars (Stage 03)
    const b = this.barBatch;
    let idx = 0;
    const wins = this.inspection?.windows || [];
    const nWins = Math.max(wins.length, 24);
    for (let i = 0; i < nWins && idx < b.maxInstances; i++) {
      const w = wins[i];
      const u = i / Math.max(1, nWins - 1);
      const z = (u - 0.5) * 5.4;
      const gain = w ? w.expected_gain : Math.max(0, Math.sin(u * Math.PI * 2 + timeSec * 0.6) * 0.45);
      const loss = w ? w.loss_fraction : 0.0;
      const selected = w ? w.selected_by_model : false;
      const h = Math.max(0.14, (Math.max(0, gain) * 3.8 + 0.12 + loss * 0.45) * (0.94 + 0.06 * Math.sin(timeSec * 2 + i)));

      b.instPos[idx * 3] = 2.8;
      b.instPos[idx * 3 + 1] = -1.6 + h * 0.5;
      b.instPos[idx * 3 + 2] = z;
      b.instScale[idx * 3] = selected ? 0.65 : 0.46;
      b.instScale[idx * 3 + 1] = h;
      b.instScale[idx * 3 + 2] = Math.max(0.10, 4.2 / nWins);

      if (selected) {
        b.instColor[idx * 4] = 0.56;
        b.instColor[idx * 4 + 1] = 0.96;
        b.instColor[idx * 4 + 2] = 0.81;
        b.instColor[idx * 4 + 3] = 1.2;
      } else if (loss > 0.15) {
        b.instColor[idx * 4] = 0.96;
        b.instColor[idx * 4 + 1] = 0.56;
        b.instColor[idx * 4 + 2] = 0.08;
        b.instColor[idx * 4 + 3] = 0.65;
      } else {
        b.instColor[idx * 4] = 0.16;
        b.instColor[idx * 4 + 1] = 0.50;
        b.instColor[idx * 4 + 2] = 0.72;
        b.instColor[idx * 4 + 3] = 0.25;
      }
      idx++;
    }
    this.core.uploadInstancedBoxes(b, idx);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    const isBoxes = this.queryField === 'boxes';
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.30, [0.35, 0.30, 0.82]);

    const floorMat = buildTRS([0, -1.65, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.28, 36.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.38, 34.0, floorMat);

    // 01 / Frozen Wav2Vec2-Base-960h Encoder slab
    const encMat = buildTRS([-5.4, 0.2, 0], [0, 0, 0], [1, 1, 1]);
    core.drawPbrMesh(this.stageSlab, encMat, vp, camera.eye, {
      color: [0.06, 0.22, 0.34],
      emissive: [0.14, 0.56, 0.85],
      emissiveStrength: 0.32,
      metallic: 0.65,
      roughness: 0.26,
      gridStrength: 0.16,
      rimColor: [0.22, 0.74, 0.97],
      rimStrength: 0.75,
    }, lights, timeSec);
    core.drawBillboard(this.labels.enc, [-5.4, 2.55, 0], 2.9, 0.82, vp, camera.right, camera.up, 0.96);

    // Query-Type embedding crystal floating above encoder→transformer seam
    const qCol = isBoxes ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.08];
    const qY = 3.15 + Math.sin(timeSec * 1.5) * 0.12;
    const qMat = buildTRS([-3.1, qY, 0], [0, timeSec * 1.1, 0], [1, 1, 1]);
    core.drawPbrMesh(this.queryCrystal, qMat, vp, camera.eye, {
      color: qCol,
      emissive: qCol,
      emissiveStrength: 0.85,
      metallic: 0.75,
      roughness: 0.16,
      rimColor: qCol,
    }, lights, timeSec);
    const qrMat = buildTRS([-3.1, qY, 0], [Math.PI * 0.35 + timeSec * 0.6, timeSec * 0.4, 0], [1, 1, 1]);
    core.drawPbrMesh(this.queryRing, qrMat, vp, camera.eye, {
      color: qCol, emissive: qCol, emissiveStrength: 0.6, metallic: 0.9, roughness: 0.2,
    }, lights, timeSec);
    core.drawBillboard(isBoxes ? this.labels.qBoxes : this.labels.qGate, [-3.1, qY + 1.35, 0], 2.4, 0.62, vp, camera.right, camera.up, 0.98);

    // 02 / 2-Layer Temporal Transformer slabs
    [-2.05, 0.15].forEach((xPos, li) => {
      const active = this.activeLayer === li;
      const m = buildTRS([xPos, 0.0, 0], [0, 0, 0], [1, 1, 1]);
      core.drawPbrMesh(this.thinSlab, m, vp, camera.eye, {
        color: active ? [0.18, 0.14, 0.36] : [0.09, 0.10, 0.22],
        emissive: [0.65, 0.54, 0.98],
        emissiveStrength: active ? 0.46 : 0.12,
        metallic: 0.6,
        roughness: 0.28,
        gridStrength: 0.14,
        rimColor: [0.65, 0.54, 0.98],
        rimStrength: active ? 1.1 : 0.4,
        highlight: active ? 0.8 : 0.0,
      }, lights, timeSec);
    });
    core.drawBillboard(this.labels.cond, [-0.95, 2.35, 0], 3.1, 0.80, vp, camera.right, camera.up, 0.96);

    // Live animated 3D attention arcs
    const arcColor = isBoxes ? [0.65, 0.54, 0.98] : [0.96, 0.66, 0.20];
    for (const arc of this.attentionArcs) {
      core.drawArcBeam(
        arc.mesh,
        vp,
        arcColor,
        timeSec,
        0.55 + arc.weight * 0.8,
        0.65 + arc.weight * 1.3,
        0.18 + arc.weight * 0.72,
      );
    }

    // 03 / Instanced 500 ms candidate window bars
    core.drawInstancedBoxes(this.barBatch, vp, camera.eye, lights.keyDir, timeSec);
    core.drawBillboard(this.labels.pool, [2.8, 2.55, 0], 3.0, 0.80, vp, camera.right, camera.up, 0.96);

    // 04 / 3-Class signed-gain output monoliths
    const probs = [
      { v: this.pHarmSpring.value, z: -1.65, col: [1.0, 0.35, 0.40], lbl: this.labels.clsH },
      { v: this.pNeuSpring.value, z: 0.0, col: [0.58, 0.69, 0.73], lbl: this.labels.clsN },
      { v: this.pRepSpring.value, z: 1.65, col: [0.56, 0.96, 0.81], lbl: this.labels.clsR },
    ];
    for (const p of probs) {
      const h = Math.max(0.28, p.v * 4.2);
      const pm = buildTRS([5.8, -1.6 + h * 0.5, p.z], [0, 0, 0], [1, h, 1]);
      core.drawPbrMesh(this.outPillar, pm, vp, camera.eye, {
        color: p.col,
        emissive: p.col,
        emissiveStrength: 0.35 + p.v * 0.45,
        metallic: 0.45,
        roughness: 0.25,
        rimColor: p.col,
        rimStrength: 0.9,
      }, lights, timeSec);
      core.drawBillboard(p.lbl, [5.8, -1.1 + h + 0.55, p.z], 1.85, 0.58, vp, camera.right, camera.up, 0.98);
    }
    core.drawBillboard(this.labels.out, [5.8, 3.25, 0], 3.0, 0.80, vp, camera.right, camera.up, 0.96);
  }

  handlePick() {}
}
