/**
 * Scene 1 — Hero & Business Problem Monument
 * "Send fifteen boxes to gate sixty."
 *
 * Full-scale interactive 3D audio stage featuring:
 *  - Dual volumetric 3D waveform ribbons with amber packet-loss fracture voids
 *  - 6 beveled word monoliths suspended over a polar radar floor
 *  - Orbiting holographic 500 ms Recovery Lens smoothly spring-gliding between
 *    "fifteen" (boxes query) and "sixty" (gate query)
 *  - 480 GPU-instanced FFT acoustic spectrogram pillars reacting to live Web Audio energy
 *  - Flowing cubic-Bezier recovery laser beams from a hovering Sender Buffer core
 */

import {
  createBeveledSlab,
  createBezierTube,
  createOctaCrystal,
  createPolarRings,
  createRadarGridLines,
  createTorus,
  createWaveformRibbon,
  createWireBox,
} from './geometry.js';
import { DampedSpring, lerp, Mat4, Vec3 } from './math.js';
import { buildShaderWaveArrays, buildTRS, makeAcousticLights } from './scene_graph.js';

const WORDS = [
  { text: 'SEND', sub: 'verb', x: -6.2, w: 1.55, lost: false, field: null },
  { text: 'FIFTEEN', sub: 'ORDER QTY', x: -3.55, w: 2.35, lost: true, field: 'boxes' },
  { text: 'BOXES', sub: 'unit', x: -1.05, w: 1.85, lost: false, field: null },
  { text: 'TO', sub: 'prep', x: 0.9, w: 1.2, lost: false, field: null },
  { text: 'GATE', sub: 'label', x: 2.85, w: 1.65, lost: false, field: null },
  { text: 'SIXTY', sub: 'GATE CODE', x: 5.55, w: 2.25, lost: true, field: 'gate' },
];

export class HeroScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'hero';
    this.queryField = 'boxes';
    this.lensX = new DampedSpring(-3.55, 85, 14);
    this.lensWidth = new DampedSpring(2.75, 85, 14);
    this.beamAlpha = new DampedSpring(1.0, 70, 14);
    this.cameraPreset = {
      target: [-0.35, 0.72, 0],
      yaw: 0.0,
      pitch: 0.19,
      distance: 21.8,
      orbitSpeed: 0.045,
      orbitMode: 'sway',
      swayAmp: 0.15,
    };

    this.grid = core.createLineMesh(createRadarGridLines(34, 34, [0.06, 0.25, 0.29], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([4.2, 7.6, 11.2, 14.8], 96, [0.14, 0.52, 0.50]));
    this.ribbonMesh = core.createMesh(createWaveformRibbon(15.6, 1.55, 160));
    this.lensMesh = core.createMesh(createBeveledSlab(1.0, 2.75, 1.45, 0.04));
    this.lensWire = core.createLineMesh(createWireBox(1.02, 2.78, 1.48, [0.56, 0.96, 0.81]));
    this.playheadMesh = core.createMesh(createBeveledSlab(0.06, 3.6, 0.06, 0.01));
    this.haloRing = core.createMesh(createTorus(6.9, 0.045, 12, 96));
    this.coreCrystal = core.createMesh(createOctaCrystal(0.55, 1.05));
    this.coreRing = core.createMesh(createTorus(0.95, 0.032, 10, 48));
    this.hoveredField = null;
    this.playbackProgress = -1;

    this.wordMeshes = WORDS.map((w) => core.createMesh(createBeveledSlab(w.w, 1.06, 0.24, 0.06)));
    this.wordLabels = WORDS.map((w) =>
      core.createTextTexture(`hero_word_${w.text}`, w.text, {
        width: 420,
        height: 156,
        fontSize: 48,
        subtext: w.sub,
        subFontSize: 20,
        accent: w.field === 'boxes' ? '#8ef4cf' : w.field === 'gate' ? '#f59e0b' : '#6f9aa8',
        bg: 'rgba(5, 16, 24, 0.94)',
        borderWidth: 4,
      }),
    );

    // Precompute recovery bezier beams from overhead sender buffer core to each lost target
    this.beamBoxes = core.createMesh(
      createBezierTube(
        Vec3.create(0, 4.35, -0.8),
        Vec3.create(-1.2, 3.4, 1.0),
        Vec3.create(-3.2, 2.3, 0.8),
        Vec3.create(-3.55, 0.72, 0.15),
        0.042,
        42,
        10,
      ),
    );
    this.beamGate = core.createMesh(
      createBezierTube(
        Vec3.create(0, 4.35, -0.8),
        Vec3.create(1.8, 3.4, 1.0),
        Vec3.create(4.6, 2.3, 0.8),
        Vec3.create(5.55, 0.72, 0.15),
        0.042,
        42,
        10,
      ),
    );
    this.senderLabel = core.createTextTexture('hero_sender', 'SENDER BUFFER', {
      width: 420,
      height: 112,
      fontSize: 34,
      subtext: 'OPT-IN LOCAL 500 ms WINDOW',
      subFontSize: 18,
      accent: '#38bdf8',
      bg: 'rgba(7, 22, 34, 0.86)',
    });
    this.lensLabelBoxes = core.createTextTexture('hero_lens_boxes', '500 ms WINDOW', {
      width: 360,
      height: 96,
      fontSize: 32,
      subtext: 'QUERY: HOW MANY BOXES?',
      subFontSize: 17,
      accent: '#8ef4cf',
    });
    this.lensLabelGate = core.createTextTexture('hero_lens_gate', '500 ms WINDOW', {
      width: 360,
      height: 96,
      fontSize: 32,
      subtext: 'QUERY: WHICH GATE?',
      subFontSize: 17,
      accent: '#f59e0b',
    });

    // GPU-instanced ambient FFT spectrogram semicircle (288 crisp pillars)
    this.specCols = 48;
    this.specRows = 4;
    this.specBatch = core.createInstancedBoxes(this.specCols * this.specRows);
    const wave = buildShaderWaveArrays(64, 42, [[0.19, 0.31], [0.73, 0.86]]);
    this.samples = wave.samples;
    this.lossMask = wave.lossMask;
    this.liveEnergy = 0.0;
    this.pickables = [];
    this.modelScratch = Mat4.create();
    this.onWordPick = null;
  }

  setQueryField(field) {
    if (field !== 'boxes' && field !== 'gate') return;
    this.queryField = field;
    const targetX = field === 'boxes' ? -3.55 : 5.55;
    this.lensX.setTarget(targetX);
    this.lensWidth.setTarget(field === 'boxes' ? 2.85 : 2.75);
    const color = field === 'boxes' ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.04];
    this.particles.emitBurst([targetX, 0.7, 0.4], color, 65, 3.2, 1.15, 6.5);
  }

  setLiveSpectrum(energy, bins64 = null, playbackProgress = -1) {
    this.liveEnergy = energy;
    this.playbackProgress = playbackProgress;
    if (bins64 && bins64.length === 64) {
      for (let i = 0; i < 64; i++) {
        this.samples[i] = lerp(this.samples[i], Math.max(0.08, bins64[i]), 0.35);
      }
    }
  }

  setHovered(meta) {
    this.hoveredField = meta && meta.type === 'hero_word' ? meta.field : null;
  }

  update(dt, timeSec) {
    this.lensX.step(dt);
    this.lensWidth.step(dt);
    this.beamAlpha.step(dt);

    // Animate 192 GPU-instanced spectrogram floor bars in a curved acoustic stage
    const b = this.specBatch;
    let idx = 0;
    for (let r = 0; r < this.specRows; r++) {
      for (let c = 0; c < this.specCols; c++) {
        const u = c / (this.specCols - 1);
        const angle = (u - 0.5) * 1.45;
        const radius = 6.2 + r * 0.92;
        const x = (u - 0.5) * 15.8;
        const z = -2.8 - r * 0.72 + Math.cos(angle * 2.0) * 0.35;

        const isLossBand = (u >= 0.19 && u <= 0.31) || (u >= 0.73 && u <= 0.86);
        const waveVal = this.samples[Math.min(63, Math.floor(u * 63))];
        const shimmer = 0.5 + 0.5 * Math.sin(timeSec * 3.1 + c * 0.42 + r * 0.9);
        const h = isLossBand
          ? 0.08 + 0.07 * shimmer
          : Math.max(0.14, (0.35 + waveVal * 1.9 + this.liveEnergy * 1.6) * (0.55 + 0.45 * shimmer) * (1 - r * 0.14));

        b.instPos[idx * 3] = x;
        b.instPos[idx * 3 + 1] = -2.1 + h * 0.5;
        b.instPos[idx * 3 + 2] = z;

        b.instScale[idx * 3] = 0.19;
        b.instScale[idx * 3 + 1] = h;
        b.instScale[idx * 3 + 2] = 0.24;

        if (isLossBand) {
          b.instColor[idx * 4] = 0.96;
          b.instColor[idx * 4 + 1] = 0.52;
          b.instColor[idx * 4 + 2] = 0.06;
          b.instColor[idx * 4 + 3] = 0.75;
        } else {
          const isBoxesZone = u >= 0.16 && u <= 0.33;
          const isGateZone = u >= 0.70 && u <= 0.88;
          if (this.queryField === 'boxes' && isBoxesZone) {
            b.instColor[idx * 4] = 0.56;
            b.instColor[idx * 4 + 1] = 0.96;
            b.instColor[idx * 4 + 2] = 0.81;
            b.instColor[idx * 4 + 3] = 0.9;
          } else if (this.queryField === 'gate' && isGateZone) {
            b.instColor[idx * 4] = 0.96;
            b.instColor[idx * 4 + 1] = 0.68;
            b.instColor[idx * 4 + 2] = 0.18;
            b.instColor[idx * 4 + 3] = 0.95;
          } else {
            b.instColor[idx * 4] = 0.08 + r * 0.03;
            b.instColor[idx * 4 + 1] = 0.52 + waveVal * 0.25;
            b.instColor[idx * 4 + 2] = 0.66 + (1 - r * 0.15) * 0.18;
            b.instColor[idx * 4 + 3] = 0.25;
          }
        }
        idx++;
      }
    }
    this.core.uploadInstancedBoxes(b, idx);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    const accent = this.queryField === 'boxes' ? [0.02, 0.74, 0.62] : [0.85, 0.48, 0.08];

    core.drawBackdrop(timeSec, camera.mouseNorm, 0.35 + this.liveEnergy, accent);

    // Polar radar stage floor
    const floorMat = buildTRS([0, -2.12, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.32, 36.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.48, 34.0, floorMat);

    // Glowing tilted orbital horizon ring
    const haloMat = buildTRS([0, -0.5, 0], [Math.PI * 0.5 + Math.sin(timeSec * 0.3) * 0.06, timeSec * 0.08, 0], [1.22, 0.85, 1]);
    core.drawPbrMesh(this.haloRing, haloMat, vp, camera.eye, {
      color: [0.08, 0.35, 0.4],
      emissive: accent,
      emissiveStrength: 0.45,
      metallic: 0.8,
      roughness: 0.2,
    }, lights, timeSec);

    // Instanced spectrogram backdrop
    core.drawInstancedBoxes(this.specBatch, vp, camera.eye, lights.keyDir, timeSec);

    // Overhead Sender Buffer Core crystal + rotating gyro ring (recessed cleanly behind label)
    const coreMat = buildTRS([0, 4.35 + Math.sin(timeSec * 1.4) * 0.12, -1.6], [0, timeSec * 0.85, 0.25], [1, 1, 1]);
    core.drawPbrMesh(this.coreCrystal, coreMat, vp, camera.eye, {
      color: [0.16, 0.62, 0.86],
      emissive: [0.10, 0.50, 0.78],
      emissiveStrength: 0.68,
      metallic: 0.78,
      roughness: 0.18,
      rimColor: [0.56, 0.96, 0.81],
    }, lights, timeSec);
    const coreRingMat = buildTRS([0, 4.35 + Math.sin(timeSec * 1.4) * 0.12, -1.6], [timeSec * 0.7, timeSec * 0.4, 0.6], [1, 1, 1]);
    core.drawPbrMesh(this.coreRing, coreRingMat, vp, camera.eye, {
      color: [0.56, 0.96, 0.81],
      emissive: [0.36, 0.78, 0.68],
      emissiveStrength: 0.42,
      metallic: 0.9,
      roughness: 0.15,
    }, lights, timeSec);

    // Dual layered 3D waveform ribbons ("Send fifteen boxes to gate sixty.")
    const isBoxes = this.queryField === 'boxes';
    const winLo = isBoxes ? 0.185 : 0.725;
    const winHi = isBoxes ? 0.315 : 0.865;
    const winCol = isBoxes ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.06];

    const ribbonBack = buildTRS([0, 1.45, -1.25], [0, 0, 0], [1, 0.72, 1]);
    core.drawWaveformRibbon(this.ribbonMesh, ribbonBack, vp, {
      time: timeSec * 0.8,
      amplitude: 0.92,
      freq: 28,
      seed: 1.9,
      liveEnergy: this.liveEnergy,
      samples: this.samples,
      lossMask: this.lossMask,
      colorIntact: [0.04, 0.36, 0.48],
      colorPeak: [0.14, 0.56, 0.76],
      opacity: 0.36,
      windowLo: winLo,
      windowHi: winHi,
      windowColor: winCol,
    });

    const ribbonFront = buildTRS([0, 1.45, -0.15], [0, 0, 0], [1, 0.88, 1]);
    core.drawWaveformRibbon(this.ribbonMesh, ribbonFront, vp, {
      time: timeSec,
      amplitude: 1.12,
      freq: 38,
      seed: 0.0,
      liveEnergy: this.liveEnergy,
      samples: this.samples,
      lossMask: this.lossMask,
      colorIntact: [0.04, 0.48, 0.54],
      colorPeak: [0.34, 0.82, 0.72],
      opacity: 0.72,
      windowLo: winLo,
      windowHi: winHi,
      windowColor: winCol,
    });

    // 6 beveled word monoliths with pickable GPU IDs
    this.pickables.length = 0;
    WORDS.forEach((w, i) => {
      const bob = Math.sin(timeSec * 1.15 + i * 0.75) * 0.07;
      const active = w.field === this.queryField;
      const hovered = w.field && w.field === this.hoveredField;
      const y = (active ? 0.14 : hovered ? 0.06 : -0.12) + bob;
      const z = active ? 0.58 : hovered ? 0.44 : 0.12;
      const s = hovered ? 1.055 : 1.0;
      const m = buildTRS([w.x, y, z], [0, 0, 0], [s, s, 1]);

      const baseCol = w.lost
        ? w.field === 'boxes'
          ? [0.07, 0.28, 0.25]
          : [0.30, 0.18, 0.05]
        : [0.07, 0.16, 0.22];
      const emCol = w.field === 'boxes'
        ? [0.42, 0.88, 0.72]
        : w.field === 'gate'
          ? [0.92, 0.58, 0.08]
          : [0, 0, 0];

      core.drawPbrMesh(this.wordMeshes[i], m, vp, camera.eye, {
        color: baseCol,
        emissive: emCol,
        emissiveStrength: active ? 0.24 : hovered ? 0.36 : w.lost ? 0.10 : 0.0,
        metallic: 0.65,
        roughness: 0.26,
        gridStrength: 0.0,
        rimStrength: active ? 0.95 : hovered ? 1.25 : 0.34,
        rimColor: w.field === 'gate' ? [0.96, 0.65, 0.16] : [0.56, 0.96, 0.81],
        highlight: active ? 0.65 : hovered ? 0.9 : 0.0,
      }, lights, timeSec);

      // Push billboard cleanly forward of slab front face (depth 0.24 -> half 0.12)
      core.drawBillboard(
        this.wordLabels[i],
        [w.x, y, z + 0.34],
        w.w * 1.0 * s,
        0.92 * s,
        vp,
        camera.right,
        camera.up,
        active || hovered ? 1.0 : 0.92,
      );

      if (w.field) {
        this.pickables.push({
          mesh: this.wordMeshes[i],
          modelMat: m,
          meta: {
            type: 'hero_word',
            field: w.field,
            tooltip: w.field === 'boxes'
              ? 'Click · Ask “How many boxes?” (0.48–1.12 s)'
              : 'Click · Ask “Which gate?” (2.38–3.04 s)',
          },
        });
      }
    });

    // Live audio playback laser playhead sweeping across the waveform ribbon
    if (this.playbackProgress >= 0 && this.playbackProgress <= 1) {
      const px = (this.playbackProgress - 0.5) * 15.6;
      const pm = buildTRS([px, 0.95, 0.62], [0, 0, 0], [1, 1, 1]);
      core.drawPbrMesh(this.playheadMesh, pm, vp, camera.eye, {
        color: [0.56, 0.96, 0.81],
        emissive: [0.56, 0.96, 0.81],
        emissiveStrength: 1.6,
        metallic: 0.2,
        roughness: 0.1,
      }, lights, timeSec);
    }

    // Flowing Bezier recovery beams from Sender Buffer down to active target
    core.drawArcBeam(
      this.beamBoxes,
      vp,
      [0.48, 0.92, 0.78],
      timeSec,
      0.85,
      isBoxes ? 1.15 : 0.25,
      isBoxes ? 0.88 : 0.14,
    );
    core.drawArcBeam(
      this.beamGate,
      vp,
      [0.95, 0.60, 0.10],
      timeSec,
      0.85,
      !isBoxes ? 1.15 : 0.25,
      !isBoxes ? 0.88 : 0.14,
    );

    // Holographic 500 ms Recovery Lens gliding over selected damaged field
    const lx = this.lensX.value;
    const lw = this.lensWidth.value;
    const lensMat = buildTRS([lx, 0.68, 0.36], [0, 0, 0], [lw, 0.96, 0.92]);
    core.drawGlassLens(this.lensMesh, lensMat, vp, camera.eye, winCol, timeSec, 0.10, 0.5 + 0.5 * Math.sin(timeSec * 3));
    core.drawLines(this.lensWire, vp, camera.eye, 0.55, 42.0, lensMat);

    // Floating crisp telemetry labels cleanly separated from rotating geometry
    core.drawBillboard(this.senderLabel, [0, 5.75, -0.4], 3.1, 0.82, vp, camera.right, camera.up, 0.98);
    core.drawBillboard(
      isBoxes ? this.lensLabelBoxes : this.lensLabelGate,
      [lx, 2.95, 0.95],
      2.65,
      0.72,
      vp,
      camera.right,
      camera.up,
      0.99,
    );
  }

  handlePick(meta) {
    if (meta && meta.type === 'hero_word' && meta.field) {
      this.setQueryField(meta.field);
      if (this.onWordPick) this.onWordPick(meta.field);
    }
  }
}
