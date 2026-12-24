/**
 * Scene 7 — 3D Codec & Gilbert–Elliott Packet-Loss Chamber
 * Compares four synchronized 3D acoustic ribbons side by side in Z depth:
 *   Row 0 (back): Original Source Waveform (cyan)
 *   Row 1:        Gilbert–Elliott Zeroed Erasures (amber fractures)
 *   Row 2:        Overlap-Add / Fade-Repeat PLC Proxy (violet concealment)
 *   Row 3 (front):500 ms Sample-Aligned Splice (mint recovered window)
 * Plus a glowing Markov Good/Bad state indicator ribbon & SNR pedestals.
 */

import {
  createCylinder,
  createPolarRings,
  createRadarGridLines,
  createTorus,
  createWaveformRibbon,
} from './geometry.js';
import { DampedSpring } from './math.js';
import { buildShaderWaveArrays, buildTRS, makeAcousticLights } from './scene_graph.js';

export class CodecScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'codec';
    this.cameraPreset = { target: [0, 0.55, 0], yaw: 0.24, pitch: 0.24, distance: 25.0, orbitSpeed: 0.018 };

    this.grid = core.createLineMesh(createRadarGridLines(32, 32, [0.06, 0.24, 0.30], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([5.4, 9.8], 72, [0.14, 0.48, 0.52]));
    this.ribbonMesh = core.createMesh(createWaveformRibbon(13.8, 1.15, 140));
    this.snrPillar = core.createMesh(createCylinder(0.36, 0.36, 1.0, 20));
    this.stateRing = core.createMesh(createTorus(0.9, 0.07, 12, 48));
    this.markovBatch = core.createInstancedBoxes(200);

    const def = buildShaderWaveArrays(64, 42, [[0.18, 0.34], [0.64, 0.78]]);
    this.envOrig = def.samples;
    this.envZero = def.samples;
    this.envOla = def.samples;
    this.envSplice = def.samples;
    this.lossMask = def.lossMask;
    this.emptyMask = new Float32Array(64);
    this.spliceLo = 0.14;
    this.spliceHi = 0.29;
    this.bundle = null;

    this.snrZero = new DampedSpring(1.4, 70, 12);
    this.snrOla = new DampedSpring(1.9, 70, 12);
    this.snrSplice = new DampedSpring(2.8, 70, 12);

    this.labels = {
      orig: core.createTextTexture('cd_orig', 'ORIGINAL SOURCE', { width: 320, height: 68, fontSize: 22, accent: '#38bdf8' }),
      zero: core.createTextTexture('cd_zero', 'BURST ERASURE', { width: 320, height: 68, fontSize: 22, accent: '#f59e0b' }),
      ola: core.createTextTexture('cd_ola', 'OLA PLC PROXY', { width: 320, height: 68, fontSize: 22, accent: '#a78bfa' }),
      splice: core.createTextTexture('cd_spl', '500 ms SPLICE', { width: 320, height: 68, fontSize: 22, accent: '#8ef4cf' }),
    };
  }

  _resampleTo64(arr) {
    const out = new Float32Array(64);
    if (!arr || !arr.length) return out;
    for (let i = 0; i < 64; i++) {
      const idx = Math.floor((i / 63) * (arr.length - 1));
      out[i] = Math.max(0.02, arr[idx]);
    }
    return out;
  }

  setBundle(bundle, spliceStartMs = 500, spliceWinMs = 500) {
    this.bundle = bundle;
    if (!bundle) return;
    this.envOrig = this._resampleTo64(bundle.envelopes?.original);
    this.envZero = this._resampleTo64(bundle.envelopes?.zero);
    this.envOla = this._resampleTo64(bundle.envelopes?.ola_decay);
    this.envSplice = this._resampleTo64(bundle.envelopes?.spliced);
    this.lossMask = this._resampleTo64(bundle.loss_mask_bins);

    const dur = Math.max(1000, bundle.duration_ms || 3400);
    this.spliceLo = spliceStartMs / dur;
    this.spliceHi = (spliceStartMs + spliceWinMs) / dur;

    const m = bundle.metrics || {};
    this.snrZero.setTarget(Math.max(0.3, ((m.zero_snr_db ?? 8) + 10) / 14));
    this.snrOla.setTarget(Math.max(0.3, ((m.ola_decay_snr_db ?? 11) + 10) / 14));
    this.snrSplice.setTarget(Math.max(0.4, ((m.spliced_snr_db ?? 18) + 10) / 14));

    // Update Markov state ribbon instances along floor front edge
    const b = this.markovBatch;
    const states = bundle.markov_states || [];
    const n = Math.min(states.length, b.maxInstances);
    for (let i = 0; i < n; i++) {
      const u = i / Math.max(1, n - 1);
      const isBad = states[i] === 1;
      b.instPos[i * 3] = (u - 0.5) * 13.8;
      b.instPos[i * 3 + 1] = isBad ? -1.42 : -1.78;
      b.instPos[i * 3 + 2] = 4.0;
      b.instScale[i * 3] = Math.max(0.05, 11.2 / n);
      b.instScale[i * 3 + 1] = isBad ? 0.65 : 0.22;
      b.instScale[i * 3 + 2] = 0.24;
      b.instColor[i * 4] = isBad ? 0.96 : 0.14;
      b.instColor[i * 4 + 1] = isBad ? 0.52 : 0.78;
      b.instColor[i * 4 + 2] = isBad ? 0.08 : 0.68;
      b.instColor[i * 4 + 3] = isBad ? 1.0 : 0.25;
    }
    this.core.uploadInstancedBoxes(b, n);
  }

  update(dt) {
    this.snrZero.step(dt);
    this.snrOla.step(dt);
    this.snrSplice.step(dt);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.28, [0.16, 0.58, 0.72]);

    const floorMat = buildTRS([0, -1.92, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.28, 36.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.36, 32.0, floorMat);
    core.drawInstancedBoxes(this.markovBatch, vp, camera.eye, lights.keyDir, timeSec);

    const rows = [
      { z: -3.2, y: 2.35, env: this.envOrig, mask: this.emptyMask, c1: [0.08, 0.52, 0.78], c2: [0.22, 0.74, 0.97], lbl: this.labels.orig, win: false },
      { z: -1.1, y: 1.45, env: this.envZero, mask: this.lossMask, c1: [0.16, 0.42, 0.48], c2: [0.46, 0.72, 0.76], lbl: this.labels.zero, win: false },
      { z: 1.0, y: 0.55, env: this.envOla, mask: this.emptyMask, c1: [0.36, 0.26, 0.68], c2: [0.65, 0.54, 0.98], lbl: this.labels.ola, win: false },
      { z: 3.0, y: -0.25, env: this.envSplice, mask: this.lossMask, c1: [0.04, 0.64, 0.58], c2: [0.56, 0.96, 0.81], lbl: this.labels.splice, win: true },
    ];

    for (const r of rows) {
      const m = buildTRS([0, r.y, r.z], [0, 0, 0], [1, 1, 1]);
      core.drawWaveformRibbon(this.ribbonMesh, m, vp, {
        time: timeSec,
        amplitude: 0.95,
        freq: 32,
        seed: r.z,
        samples: r.env,
        lossMask: r.mask,
        colorIntact: r.c1,
        colorPeak: r.c2,
        colorLoss: [0.96, 0.54, 0.06],
        opacity: 0.72,
        windowLo: r.win ? this.spliceLo : -1,
        windowHi: r.win ? this.spliceHi : -1,
        windowColor: [0.56, 0.96, 0.81],
      });
      core.drawBillboard(r.lbl, [-7.6, r.y + 0.15, r.z], 2.25, 0.48, vp, camera.right, camera.up, 0.96);
    }

    // Right-hand SNR comparison pedestals
    const snrs = [
      { h: this.snrZero.value, x: 8.1, z: -1.1, col: [0.96, 0.56, 0.08] },
      { h: this.snrOla.value, x: 8.1, z: 1.0, col: [0.65, 0.54, 0.98] },
      { h: this.snrSplice.value, x: 8.1, z: 3.0, col: [0.56, 0.96, 0.81] },
    ];
    for (const s of snrs) {
      core.drawPbrMesh(this.snrPillar, buildTRS([s.x, -1.9 + s.h * 0.5, s.z], [0, 0, 0], [1, s.h, 1]), vp, camera.eye, {
        color: s.col, emissive: s.col, emissiveStrength: 0.42, metallic: 0.65, roughness: 0.24,
      }, lights, timeSec);
    }
  }

  handlePick() {}
}
