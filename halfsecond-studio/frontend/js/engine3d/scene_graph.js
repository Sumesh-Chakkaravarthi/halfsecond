/**
 * HalfSecond Studio — Lightweight Hierarchical 3D Scene Graph & Transform Utilities
 */

import { easeInOutCubic, Mat4, Quat, Vec3 } from './math.js';

export class TransformNode {
  constructor(name = 'node') {
    this.name = name;
    this.position = Vec3.create(0, 0, 0);
    this.rotation = Quat.create();
    this.scale = Vec3.create(1, 1, 1);
    this.localMatrix = Mat4.create();
    this.worldMatrix = Mat4.create();
    this.children = [];
    this.parent = null;
    this.visible = true;
    this.meta = {};
  }

  add(child) {
    if (child.parent) child.parent.remove(child);
    child.parent = this;
    this.children.push(child);
    return child;
  }

  remove(child) {
    const idx = this.children.indexOf(child);
    if (idx !== -1) {
      this.children.splice(idx, 1);
      child.parent = null;
    }
  }

  setPosition(x, y, z) {
    Vec3.set(this.position, x, y, z);
    return this;
  }

  setScale(x, y, z) {
    Vec3.set(this.scale, x, y, z);
    return this;
  }

  setEuler(rx, ry, rz) {
    Quat.fromEuler(this.rotation, rx, ry, rz);
    return this;
  }

  updateWorld(parentMat = null) {
    Mat4.fromTRS(this.localMatrix, this.position, this.rotation, this.scale);
    if (parentMat) {
      Mat4.multiply(this.worldMatrix, parentMat, this.localMatrix);
    } else {
      Mat4.copy(this.worldMatrix, this.localMatrix);
    }
    for (let i = 0; i < this.children.length; i++) {
      this.children[i].updateWorld(this.worldMatrix);
    }
  }
}

export function buildTRS(pos, euler, scale, out = Mat4.create()) {
  const q = Quat.fromEuler(Quat.create(), euler[0], euler[1], euler[2]);
  return Mat4.fromTRS(out, pos, q, scale);
}

/** Shared cinematic lighting rig tailored to HalfSecond's deep teal-amber aesthetic. */
export function makeAcousticLights(timeSec = 0) {
  return {
    keyDir: Vec3.normalize(Vec3.create(), [0.42, 0.78, 0.52]),
    keyColor: new Float32Array([1.35, 1.52, 1.58]),
    pos0: new Float32Array([
      -5.5 + Math.sin(timeSec * 0.45) * 1.4,
      4.2,
      4.5 + Math.cos(timeSec * 0.35) * 1.1,
    ]),
    col0: new Float32Array([0.9, 3.2, 2.55]), // Mint repair key
    pos1: new Float32Array([
      5.8 + Math.cos(timeSec * 0.4) * 1.3,
      3.4,
      3.8 + Math.sin(timeSec * 0.5) * 1.2,
    ]),
    col1: new Float32Array([3.1, 1.75, 0.32]), // Amber loss accent
  };
}

/** Reusable tween manager for smooth 3D transitions & shockwave reveals. */
export class TweenRunner {
  constructor() {
    this.active = [];
  }

  add({ duration = 0.6, ease = easeInOutCubic, onUpdate, onDone }) {
    this.active.push({ elapsed: 0, duration: Math.max(duration, 0.01), ease, onUpdate, onDone });
  }

  update(dt) {
    for (let i = this.active.length - 1; i >= 0; i--) {
      const tw = this.active[i];
      tw.elapsed += dt;
      const t = Math.min(tw.elapsed / tw.duration, 1);
      tw.onUpdate(tw.ease(t), t);
      if (t >= 1) {
        if (tw.onDone) tw.onDone();
        this.active.splice(i, 1);
      }
    }
  }

  clear() {
    this.active.length = 0;
  }
}

/** Helper generating a smooth 64-bin waveform envelope & loss mask for shader uniforms. */
export function buildShaderWaveArrays(bins = 64, seed = 42, lossSpansNorm = [[0.18, 0.31], [0.68, 0.80]]) {
  const samples = new Float32Array(bins);
  const lossMask = new Float32Array(bins);
  for (let i = 0; i < bins; i++) {
    const u = i / (bins - 1);
    // Speech syllable contour peaks around canonical word positions
    const syl =
      Math.exp(-Math.pow((u - 0.11) / 0.06, 2)) * 0.58 +
      Math.exp(-Math.pow((u - 0.25) / 0.07, 2)) * 0.96 +
      Math.exp(-Math.pow((u - 0.40) / 0.065, 2)) * 0.72 +
      Math.exp(-Math.pow((u - 0.51) / 0.04, 2)) * 0.34 +
      Math.exp(-Math.pow((u - 0.61) / 0.055, 2)) * 0.68 +
      Math.exp(-Math.pow((u - 0.76) / 0.08, 2)) * 0.94 +
      Math.exp(-Math.pow((u - 0.91) / 0.05, 2)) * 0.22;
    const ripple = 0.85 + 0.15 * Math.sin(u * 42 + seed * 1.7);
    samples[i] = Math.min(1.0, Math.max(0.05, syl * ripple));

    let lost = 0;
    for (const [lo, hi] of lossSpansNorm) {
      if (u >= lo && u <= hi) {
        lost = 1.0;
        break;
      }
    }
    lossMask[i] = lost;
  }
  return { samples, lossMask };
}
