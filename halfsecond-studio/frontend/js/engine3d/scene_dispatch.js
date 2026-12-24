/**
 * Scene 5 — Live Push-to-Talk Dispatch Client-Server Tunnel (Blueprint page 8)
 * Visualizes:
 *  - Local Client Node + rotating circular TTL-expiring Sample-Indexed Buffer Ring
 *  - Degraded streaming channel Bezier tunnel with animated flying packets
 *  - Return 500 ms Bounded Request beam (turns coral on fault injection!)
 *  - Receiver FastAPI + Frozen ASR Re-Decode Core
 *  - RFC 7587 Byte Comparison Towers (Opus 16 kb/s vs PCM16 500 ms trap)
 */

import {
  createBeveledSlab,
  createBezierTube,
  createCylinder,
  createOctaCrystal,
  createPolarRings,
  createRadarGridLines,
  createSphere,
  createTorus,
} from './geometry.js';
import { DampedSpring, Vec3 } from './math.js';
import { buildTRS, makeAcousticLights } from './scene_graph.js';

export class DispatchScene {
  constructor(core, particles) {
    this.core = core;
    this.particles = particles;
    this.id = 'dispatch';
    this.cameraPreset = { target: [0, 0.65, 0], yaw: 0.04, pitch: 0.18, distance: 23.0, orbitSpeed: 0.016 };

    this.grid = core.createLineMesh(createRadarGridLines(32, 32, [0.06, 0.25, 0.29], [0.18, 0.65, 0.56]));
    this.rings = core.createLineMesh(createPolarRings([5.0, 9.5], 72, [0.16, 0.48, 0.58]));
    this.clientCore = core.createMesh(createSphere(0.95, 24, 18));
    this.bufferRing = core.createMesh(createTorus(1.85, 0.08, 14, 72));
    this.receiverCore = core.createMesh(createOctaCrystal(0.95, 1.85));
    this.receiverRing = core.createMesh(createTorus(1.55, 0.05, 12, 64));
    this.packetMesh = core.createMesh(createBeveledSlab(0.42, 0.28, 0.28, 0.04));
    this.conduitRing = core.createMesh(createTorus(0.76, 0.028, 10, 36));
    this.towerMesh = core.createMesh(createCylinder(0.46, 0.46, 1.0, 24));

    this.forwardArc = core.createMesh(
      createBezierTube(Vec3.create(-4.6, 0.75, 0), Vec3.create(-1.6, 2.35, 0.8), Vec3.create(1.6, 2.35, 0.8), Vec3.create(4.6, 0.75, 0), 0.045, 44, 10),
    );
    this.returnArc = core.createMesh(
      createBezierTube(Vec3.create(4.6, 0.15, -0.4), Vec3.create(1.6, -1.25, -1.2), Vec3.create(-1.6, -1.25, -1.2), Vec3.create(-4.6, 0.15, -0.4), 0.055, 44, 10),
    );

    this.lblClient = core.createTextTexture('dsp_cli', 'LOCAL CLIENT BUFFER', { width: 390, height: 92, fontSize: 28, subtext: 'OPT-IN · 16 kHz PCM16 RING', subFontSize: 16, accent: '#8ef4cf' });
    this.lblServer = core.createTextTexture('dsp_srv', 'RECEIVER · FASTAPI', { width: 390, height: 92, fontSize: 28, subtext: '1-REQ LIMIT · RE-DECODE', subFontSize: 16, accent: '#38bdf8' });
    this.lblOpus = core.createTextTexture('dsp_opus', 'OPUS 6s', { width: 220, height: 76, fontSize: 28, subtext: '12,000 B', subFontSize: 20, accent: '#8ef4cf' });
    this.lblPcm = core.createTextTexture('dsp_pcm', 'RAW 500ms', { width: 240, height: 76, fontSize: 26, subtext: '16,000 B TRAP', subFontSize: 19, accent: '#f59e0b' });

    this.bufferActive = true;
    this.ttlFraction = 1.0;
    this.lastOutcome = 'idle';
    this.returnPulse = new DampedSpring(0.0, 50, 10);
    this.opusH = new DampedSpring(1.8, 70, 13);
    this.pcmH = new DampedSpring(2.4, 70, 13);
  }

  setTurnState({ bufferActive = true, ttlFraction = 1.0, outcome = 'idle', opusBytes = 12000, pcmBytes = 16000 }) {
    this.bufferActive = bufferActive;
    this.ttlFraction = Math.max(0, Math.min(1, ttlFraction));
    this.lastOutcome = outcome;
    this.opusH.setTarget(Math.max(0.5, (opusBytes / 20000) * 3.0));
    this.pcmH.setTarget(Math.max(0.6, (pcmBytes / 20000) * 3.0));

    if (outcome && outcome !== 'idle') {
      this.returnPulse.snap(1.8);
      this.returnPulse.setTarget(0.25);
      const ok = outcome === 'REPAIRED';
      const col = ok ? [0.56, 0.96, 0.81] : [1.0, 0.35, 0.40];
      this.particles.emitBurst([ok ? -4.8 : 0.0, 0.8, 0], col, ok ? 85 : 95, ok ? 3.2 : 4.6, 1.3, 7.0);
    }
  }

  update(dt) {
    this.returnPulse.step(dt);
    this.opusH.step(dt);
    this.pcmH.step(dt);
  }

  render(camera, timeSec) {
    const core = this.core;
    const lights = makeAcousticLights(timeSec);
    const vp = camera.viewProjMat;
    const okColor = this.bufferActive ? [0.56, 0.96, 0.81] : [1.0, 0.35, 0.40];
    core.drawBackdrop(timeSec, camera.mouseNorm, 0.30, [0.04, 0.56, 0.72]);

    const floorMat = buildTRS([0, -2.05, 0], [0, 0, 0], [1, 1, 1]);
    core.drawLines(this.grid, vp, camera.eye, 0.28, 36.0, floorMat);
    core.drawLines(this.rings, vp, camera.eye, 0.38, 32.0, floorMat);

    // Local Client Mic Core & Circular Buffer TTL Ring
    const cMat = buildTRS([-5.2, 0.5, 0], [0, timeSec * 0.4, 0], [1, 1, 1]);
    core.drawPbrMesh(this.clientCore, cMat, vp, camera.eye, {
      color: this.bufferActive ? [0.08, 0.36, 0.32] : [0.28, 0.12, 0.14],
      emissive: okColor,
      emissiveStrength: this.bufferActive ? 0.45 : 0.28,
      metallic: 0.65,
      roughness: 0.24,
      gridStrength: 0.12,
      rimColor: okColor,
      rimStrength: 1.0,
    }, lights, timeSec);

    const ringScale = 0.82 + 0.18 * this.ttlFraction;
    const rMat = buildTRS([-5.2, 0.5, 0], [Math.PI * 0.5 + Math.sin(timeSec * 0.7) * 0.22, timeSec * 0.8, 0], [ringScale, ringScale, ringScale]);
    core.drawPbrMesh(this.bufferRing, rMat, vp, camera.eye, {
      color: okColor,
      emissive: okColor,
      emissiveStrength: this.bufferActive ? 0.78 : 0.22,
      metallic: 0.9,
      roughness: 0.16,
    }, lights, timeSec);
    core.drawBillboard(this.lblClient, [-5.2, 3.05, 0], 3.1, 0.76, vp, camera.right, camera.up, 0.98);

    // Receiver FastAPI / Re-decode Core
    const sMat = buildTRS([5.2, 0.5, 0], [0, -timeSec * 0.55, 0], [1, 1, 1]);
    core.drawPbrMesh(this.receiverCore, sMat, vp, camera.eye, {
      color: [0.12, 0.36, 0.56],
      emissive: [0.22, 0.74, 0.97],
      emissiveStrength: 0.62,
      metallic: 0.72,
      roughness: 0.2,
      rimColor: [0.22, 0.74, 0.97],
      rimStrength: 1.0,
    }, lights, timeSec);
    const srMat = buildTRS([5.2, 0.5, 0], [timeSec * 0.5, 0.4, 0], [1, 1, 1]);
    core.drawPbrMesh(this.receiverRing, srMat, vp, camera.eye, {
      color: [0.22, 0.74, 0.97],
      emissive: [0.22, 0.74, 0.97],
      emissiveStrength: 0.65,
      metallic: 0.88,
      roughness: 0.16,
    }, lights, timeSec);
    core.drawBillboard(this.lblServer, [5.2, 3.05, 0], 3.1, 0.76, vp, camera.right, camera.up, 0.98);

    // Forward degraded audio stream conduit rings + return 500 ms recovery beam
    core.drawArcBeam(this.forwardArc, vp, [0.20, 0.72, 0.96], timeSec, 0.85, 0.9, 0.72);
    for (let r = 0; r < 5; r++) {
      const rt = (r + 1) / 6;
      const ru = 1 - rt;
      const rx = ru * ru * ru * -4.6 + 3 * ru * ru * rt * -1.6 + 3 * ru * rt * rt * 1.6 + rt * rt * rt * 4.6;
      const ry = ru * ru * ru * 0.75 + 3 * ru * ru * rt * 2.35 + 3 * ru * rt * rt * 2.35 + rt * rt * rt * 0.75;
      const rz = 3 * ru * ru * rt * 0.8 + 3 * ru * rt * rt * 0.8;
      const rm = buildTRS([rx, ry, rz], [0, Math.PI * 0.5, timeSec * 0.8 + r], [1, 1, 1]);
      core.drawPbrMesh(this.conduitRing, rm, vp, camera.eye, {
        color: [0.16, 0.54, 0.72],
        emissive: [0.16, 0.62, 0.86],
        emissiveStrength: 0.28,
        metallic: 0.85,
        roughness: 0.22,
      }, lights, timeSec);
    }
    const retFault = this.lastOutcome === 'MISSING_FALLBACK' || this.lastOutcome === 'LATE_DISCARDED' || this.lastOutcome === 'EXPIRED' || this.lastOutcome === 'DUPLICATE_BLOCKED';
    const retCol = retFault ? [1.0, 0.35, 0.40] : [0.56, 0.96, 0.81];
    core.drawArcBeam(this.returnArc, vp, retCol, timeSec, 1.25, 0.75 + this.returnPulse.value * 0.7, 0.86);

    // Flying audio packet blocks moving along forward arc (amber drop glitch every 4th packet)
    for (let i = 0; i < 6; i++) {
      const t = (timeSec * 0.34 + i / 6) % 1;
      const u = 1 - t;
      const px = u * u * u * -4.6 + 3 * u * u * t * -1.6 + 3 * u * t * t * 1.6 + t * t * t * 4.6;
      const py = u * u * u * 0.75 + 3 * u * u * t * 2.35 + 3 * u * t * t * 2.35 + t * t * t * 0.75;
      const pz = 3 * u * u * t * 0.8 + 3 * u * t * t * 0.8;
      const isLost = i === 2 || i === 4;
      const pm = buildTRS([px, py, pz], [0, timeSec * 2 + i, 0], [1, 1, 1]);
      core.drawPbrMesh(this.packetMesh, pm, vp, camera.eye, {
        color: isLost ? [0.96, 0.56, 0.08] : [0.22, 0.74, 0.97],
        emissive: isLost ? [0.96, 0.56, 0.08] : [0.16, 0.58, 0.84],
        emissiveStrength: isLost ? 0.58 : 0.25,
        metallic: 0.65,
        roughness: 0.25,
      }, lights, timeSec);
    }

    // Center byte-budget comparison pedestals (Opus 6s vs Raw 500ms PCM16 trap!)
    const oh = this.opusH.value;
    const ph = this.pcmH.value;
    core.drawPbrMesh(this.towerMesh, buildTRS([-0.95, -2.0 + oh * 0.5, -2.2], [0, 0, 0], [1, oh, 1]), vp, camera.eye, {
      color: [0.18, 0.72, 0.60], emissive: [0.26, 0.78, 0.64], emissiveStrength: 0.18, metallic: 0.70, roughness: 0.22, rimColor: [0.56, 0.96, 0.81], rimStrength: 0.9,
    }, lights, timeSec);
    core.drawBillboard(this.lblOpus, [-0.95, -2.0 + oh + 0.68, -2.2], 1.75, 0.6, vp, camera.right, camera.up, 0.98);

    core.drawPbrMesh(this.towerMesh, buildTRS([0.95, -2.0 + ph * 0.5, -2.2], [0, 0, 0], [1, ph, 1]), vp, camera.eye, {
      color: [0.76, 0.44, 0.06], emissive: [0.85, 0.48, 0.06], emissiveStrength: 0.22, metallic: 0.70, roughness: 0.22, rimColor: [0.96, 0.65, 0.16], rimStrength: 0.9,
    }, lights, timeSec);
    core.drawBillboard(this.lblPcm, [0.95, -2.0 + ph + 0.68, -2.2], 1.85, 0.6, vp, camera.right, camera.up, 0.98);
  }

  handlePick() {}
}
