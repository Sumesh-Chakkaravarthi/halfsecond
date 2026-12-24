/**
 * Scene 2 — Interactive 3D Replay Lab
 * Renders real HalfSecond/example/cases.npz paired calls in 3D space:
 *  - 6 floating monolithic digit pillars (Order Code 0–2 | Gate Code 3–5)
 *  - Height-encoded missing-frame amber fracture bars floating inside each slot
 *  - Direct GPU raycast clicking on any of the 3 active field pillars to request replay
 *  - Sender Buffer Core shooting a repair laser beam to the selected digit
 *  - Dynamic particle burst (+1 Mint Repair | 0 Neutral | −1 Coral Fracture)
 */

import {
  createBeveledSlab,
  createBezierTube,
  createOctaCrystal,
  createPolarRings,
  createRadarGridLines,
  createWireBox,
} from './geometry.js';
import { DampedSpring, Mat4, Vec3 } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

export class ReplayScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'replay';
    this.cameraPreset = {
      target: [0, 0.72, 0],
      yaw: 0.0,
      pitch: 0.16,
      distance: 21.4,
      orbitSpeed: 0.036,
      orbitMode: 'sway',
      swayAmp: 0.12,
    };
    this.hoveredSlot = null;

    this.grid = core.createLineMesh(createRadarGridLines(28, 28, [0.06, 0.25, 0.29], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([4.8, 8.6], 72, [0.14, 0.48, 0.48]));
    this.pillarMesh = core.createMesh(createBeveledSlab(1.85, 2.55, 0.48, 0.09));
    this.slotFrame = core.createLineMesh(createWireBox(2.05, 2.75, 0.68, [0.56, 0.96, 0.81]));
    this.senderCore = core.createMesh(createOctaCrystal(0.55, 1.0));
    this.lossBarBatch = core.createInstancedBoxes(96);

    this.slotX = [-5.25, -3.15, -1.05, 1.05, 3.15, 5.25];
    this.pillarY = Array.from({ length: 6 }, () => new DampedSpring(0, 110, 14));
    this.lensX = new DampedSpring(-3.15, 100, 15);
    this.activeCall = null;
    this.activeField = 0; // 0 = order, 1 = gate
    this.selectedSlot = null; // null | -1 | 0 | 1 | 2
    this.pickables = [];
    this.onSlotPick = null;
    this.beams = this.slotX.map((x) =>
      core.createMesh(
        createBezierTube(
          Vec3.create(0, 4.15, -1.2),
          Vec3.create(x * 0.35, 3.4, 0.5),
          Vec3.create(x * 0.85, 2.3, 0.9),
          Vec3.create(x, 0.5, 0.45),
          0.045,
          36,
          8,
        ),
      ),
    );
    this.senderLabel = core.createTextTexture('replay_sender', 'SENDER 500 ms BUFFER', {
      width: 440,
      height: 100,
      fontSize: 30,
      subtext: 'ONE MANDATORY / OPTIONAL WINDOW',
      subFontSize: 17,
      accent: '#38bdf8',
    });
    this.headerOrder = core.createTextTexture('rep_hdr_order', 'ORDER CODE · 0.0–1.5 s', {
      width: 420,
      height: 82,
      fontSize: 28,
      accent: '#8ef4cf',
    });
    this.headerGate = core.createTextTexture('rep_hdr_gate', 'GATE CODE · 1.5–3.0 s', {
      width: 420,
      height: 82,
      fontSize: 28,
      accent: '#f59e0b',
    });
    this.digitTex = new Array(6).fill(null);
    this.lastOutcomeKey = '';
  }

  setState(callDetail, fieldIdx, selectedSlot, triggerBurst = false) {
    this.activeCall = callDetail;
    this.activeField = fieldIdx;
    this.selectedSlot = selectedSlot;

    if (callDetail) {
      this._refreshLabels();
      const targetIdx = selectedSlot !== null && selectedSlot >= 0 ? selectedSlot : (fieldIdx === 0 ? callDetail.order.forced_learned : callDetail.gate.forced_learned);
      const worldSlot = fieldIdx * 3 + Math.max(0, Math.min(2, targetIdx));
      this.lensX.setTarget(this.slotX[worldSlot]);

      for (let i = 0; i < 6; i++) {
        const inField = Math.floor(i / 3) === fieldIdx;
        const isPicked = inField && selectedSlot === (i % 3);
        this.pillarY[i].setTarget(isPicked ? 0.62 : inField ? 0.14 : -0.35);
      }

      if (triggerBurst && selectedSlot !== null && selectedSlot >= 0) {
        const q = fieldIdx === 0 ? callDetail.order : callDetail.gate;
        const deltaVal = q.delta[selectedSlot];
        const col = deltaVal === 1 ? [0.56, 0.96, 0.81] : deltaVal === -1 ? [1.0, 0.35, 0.40] : [0.58, 0.72, 0.82];
        const key = `${callDetail.call_index}-${fieldIdx}-${selectedSlot}`;
        if (key !== this.lastOutcomeKey) {
          this.lastOutcomeKey = key;
          this.particles.emitBurst([this.slotX[worldSlot], 0.85, 0.55], col, deltaVal === 0 ? 35 : 85, deltaVal === -1 ? 4.4 : 3.2, 1.2, deltaVal === -1 ? 8.0 : 6.5);
        }
      }
    }
  }

  setHovered(meta) {
    this.hoveredSlot = meta && meta.type === 'replay_slot' ? meta.slot : null;
  }

  _refreshLabels() {
    const call = this.activeCall;
    if (!call) return;
    for (let f = 0; f < 2; f++) {
      const q = f === 0 ? call.order : call.gate;
      for (let j = 0; j < 3; j++) {
        const idx = f * 3 + j;
        const isActiveField = f === this.activeField;
        const isPicked = isActiveField && this.selectedSlot === j;
        const shownDigit = isPicked ? q.sender_prediction[j] : q.received[j];
        const gainPct = (q.predicted_gain[j] * 100).toFixed(1);
        const lossPct = Math.round(q.lost[j] * 100);
        const deltaTag = isPicked
          ? q.delta[j] === 1
            ? 'FIXED (+1)'
            : q.delta[j] === -1
              ? 'BROKE (−1)'
              : 'NO CHANGE (0)'
          : `LOST ${lossPct}% · +${gainPct}pp`;
        const accent = isPicked
          ? q.delta[j] === 1
            ? '#8ef4cf'
            : q.delta[j] === -1
              ? '#ff5a67'
              : '#93b0b8'
          : isActiveField && j === q.forced_learned
            ? '#8ef4cf'
            : q.lost[j] > 0.35
              ? '#f59e0b'
              : '#38bdf8';
        this.digitTex[idx] = this.core.createTextTexture(`rep_d_${idx}`, String(shownDigit), {
          width: 320,
          height: 410,
          fontSize: 168,
          subtext: deltaTag,
          subFontSize: 22,
          accent,
          bg: isActiveField ? 'rgba(6, 20, 29, 0.90)' : 'rgba(6, 15, 22, 0.65)',
          borderWidth: isPicked ? 6 : 3,
        });
      }
    }
  }

  update(dt, timeSec) {
    this.lensX.step(dt);
    for (let i = 0; i < 6; i++) this.pillarY[i].step(dt);

    // Build GPU-instanced packet-loss amber bars & predicted gain mint bars beneath each slot
    const b = this.lossBarBatch;
    let idx = 0;
    if (this.activeCall) {
      for (let f = 0; f < 2; f++) {
        const q = f === 0 ? this.activeCall.order : this.activeCall.gate;
        for (let j = 0; j < 3; j++) {
          const sx = this.slotX[f * 3 + j];
          const lost = q.lost[j];
          const gain = Math.max(0, q.predicted_gain[j]);
          // Loss amber column (left side of pedestal)
          const lh = Math.max(0.08, lost * 2.2);
          b.instPos[idx * 3] = sx - 0.35;
          b.instPos[idx * 3 + 1] = -2.0 + lh * 0.5;
          b.instPos[idx * 3 + 2] = 0.85;
          b.instScale[idx * 3] = 0.42;
          b.instScale[idx * 3 + 1] = lh;
          b.instScale[idx * 3 + 2] = 0.28;
          b.instColor[idx * 4] = 0.96;
          b.instColor[idx * 4 + 1] = 0.56;
          b.instColor[idx * 4 + 2] = 0.08;
          b.instColor[idx * 4 + 3] = lost > 0.3 ? 0.95 : 0.35;
          idx++;

          // Predicted gain mint column (right side of pedestal)
          const gh = Math.max(0.08, gain * 2.6 + 0.05 * Math.sin(timeSec * 2 + j));
          b.instPos[idx * 3] = sx + 0.35;
          b.instPos[idx * 3 + 1] = -2.0 + gh * 0.5;
          b.instPos[idx * 3 + 2] = 0.85;
          b.instScale[idx * 3] = 0.42;
          b.instScale[idx * 3 + 1] = gh;
          b.instScale[idx * 3 + 2] = 0.28;
          b.instColor[idx * 4] = 0.56;
          b.instColor[idx * 4 + 1] = 0.96;
          b.instColor[idx * 4 + 2] = 0.81;
          b.instColor[idx * 4 + 3] = f === this.activeField ? 0.92 : 0.25;
          idx++;
        }
      }
    }
    this.core.uploadInstancedBoxes(b, idx);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.28, this.activeField === 0 ? [0.02, 0.72, 0.62] : [0.82, 0.46, 0.08]);

    const floorMat = buildTRS([0, -2.02, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.30, 34.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.42, 30.0, floorMat);

    // Sender Buffer Core
    const sMat = buildTRS([0, 4.15 + Math.sin(timeSec * 1.3) * 0.1, -1.2], [0, timeSec * 0.9, 0], [1, 1, 1]);
    core.drawPbrMesh(this.senderCore, sMat, vp, camera.eye, {
      color: [0.22, 0.74, 0.97],
      emissive: [0.22, 0.74, 0.97],
      emissiveStrength: 1.0,
      metallic: 0.8,
      roughness: 0.18,
    }, lights, timeSec);
    core.drawBillboard(this.senderLabel, [0, 5.45, -0.8], 3.3, 0.75, vp, camera.right, camera.up, 0.98);

    // Field group headers
    core.drawBillboard(this.headerOrder, [-3.15, 2.38, 0.1], 3.8, 0.72, vp, camera.right, camera.up, this.activeField === 0 ? 1.0 : 0.42);
    core.drawBillboard(this.headerGate, [3.15, 2.38, 0.1], 3.8, 0.72, vp, camera.right, camera.up, this.activeField === 1 ? 1.0 : 0.42);

    core.drawInstancedBoxes(this.lossBarBatch, vp, camera.eye, lights.keyDir, timeSec);

    this.pickables.length = 0;
    for (let i = 0; i < 6; i++) {
      const f = Math.floor(i / 3);
      const j = i % 3;
      const active = f === this.activeField;
      const picked = active && this.selectedSlot === j;
      const hovered = active && this.hoveredSlot === j;
      const q = this.activeCall ? (f === 0 ? this.activeCall.order : this.activeCall.gate) : null;
      const y = this.pillarY[i].value + (hovered && !picked ? 0.16 : 0) + Math.sin(timeSec * 1.2 + i * 0.6) * 0.05;
      const z = picked ? 0.55 : hovered ? 0.38 : active ? 0.15 : -0.45;
      const sc = hovered && !picked ? 1.03 : 1.0;
      const m = buildTRS([this.slotX[i], y, z], [0, picked ? Math.sin(timeSec * 1.5) * 0.08 : 0, 0], [sc, sc, 1]);

      let rimCol = [0.22, 0.74, 0.97];
      let emCol = [0, 0, 0];
      let emStr = 0.0;
      if (q) {
        if (picked) {
          const d = q.delta[j];
          rimCol = d === 1 ? [0.56, 0.96, 0.81] : d === -1 ? [1.0, 0.35, 0.40] : [0.6, 0.72, 0.8];
          emCol = rimCol;
          emStr = 0.48;
        } else if (active && j === q.forced_learned) {
          rimCol = [0.56, 0.96, 0.81];
          emCol = rimCol;
          emStr = 0.18;
        } else if (q.lost[j] > 0.35) {
          rimCol = [0.96, 0.56, 0.08];
          emCol = rimCol;
          emStr = 0.12;
        }
      }

      core.drawPbrMesh(this.pillarMesh, m, vp, camera.eye, {
        color: active ? [0.06, 0.15, 0.22] : [0.04, 0.10, 0.14],
        emissive: emCol,
        emissiveStrength: picked ? 0.24 : hovered ? 0.28 : active ? emStr * 0.65 : 0.0,
        metallic: 0.62,
        roughness: 0.26,
        gridStrength: 0.0,
        rimStrength: picked || hovered ? 1.15 : active ? 0.55 : 0.18,
        rimColor: rimCol,
        highlight: picked ? 0.55 : hovered ? 0.75 : 0.0,
      }, lights, timeSec);

      if (this.digitTex[i]) {
        core.drawBillboard(this.digitTex[i], [this.slotX[i], y, z + 0.42], 1.72 * sc, 2.22 * sc, vp, camera.right, camera.up, active ? 1.0 : 0.48);
      }

      if (active) {
        const lossPct = q ? Math.round(q.lost[j] * 100) : 0;
        const gainPp = q ? (q.predicted_gain[j] * 100).toFixed(1) : '0.0';
        this.pickables.push({
          mesh: this.pillarMesh,
          modelMat: m,
          meta: {
            type: 'replay_slot',
            field: f,
            slot: j,
            tooltip: `Click · Replay digit ${j + 1} (${lossPct}% lost · est +${gainPp} pp)`,
          },
        });
      }
    }

    // Active recovery laser beam & wire focus cage
    if (this.activeCall && this.selectedSlot !== null && this.selectedSlot >= 0) {
      const worldSlot = this.activeField * 3 + this.selectedSlot;
      const q = this.activeField === 0 ? this.activeCall.order : this.activeCall.gate;
      const d = q.delta[this.selectedSlot];
      const beamCol = d === 1 ? [0.56, 0.96, 0.81] : d === -1 ? [1.0, 0.35, 0.40] : [0.38, 0.72, 0.95];
      core.drawArcBeam(this.beams[worldSlot], vp, beamCol, timeSec, 1.25, 1.85, 0.95);
    }

    const lensMat = buildTRS([this.lensX.value, this.pillarY[this.activeField * 3].value * 0.4 + 0.12, 0.22], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.slotFrame, vp, camera.eye, 0.78, 36.0, lensMat);
  }

  handlePick(meta) {
    if (meta && meta.type === 'replay_slot' && this.onSlotPick) {
      this.onSlotPick(meta.slot);
    }
  }
}
