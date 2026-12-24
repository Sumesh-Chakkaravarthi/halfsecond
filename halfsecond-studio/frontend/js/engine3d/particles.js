/**
 * HalfSecond Studio — GPU Particle System & BurstFX Emitter
 * Renders thousands of ambient acoustic dust particles plus dynamic event bursts
 * (mint repair implosions, amber packet-loss shatters, coral −1 regression sparks).
 */

import { mulberry32 } from './math.js';

export class ParticleSystem {
  constructor(core, ambientCount = 1400, maxBurst = 900) {
    this.core = core;
    this.gl = core.gl;
    this.ambientCount = ambientCount;
    this.maxBurst = maxBurst;

    this._initAmbient();
    this._initBursts();
  }

  _createVao(posArr, colArr, sizeArr, phaseArr, alphaArr, usage) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const makeBuf = (loc, data) => {
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, loc <= 1 ? 3 : 1, gl.FLOAT, false, 0, 0);
      return buf;
    };

    const bufs = {
      pos: makeBuf(0, posArr),
      col: makeBuf(1, colArr),
      size: makeBuf(2, sizeArr),
      phase: makeBuf(3, phaseArr),
      alpha: makeBuf(4, alphaArr),
    };
    gl.bindVertexArray(null);
    return { vao, bufs };
  }

  _initAmbient() {
    const rand = mulberry32(20261223);
    const n = this.ambientCount;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const size = new Float32Array(n);
    const phase = new Float32Array(n);
    const alpha = new Float32Array(n);

    const palette = [
      [0.56, 0.96, 0.81], // mint
      [0.22, 0.74, 0.97], // cyan
      [0.08, 0.65, 0.58], // teal
      [0.96, 0.64, 0.14], // rare amber
    ];

    for (let i = 0; i < n; i++) {
      const radius = 3.5 + rand() * 24.0;
      const angle = rand() * Math.PI * 2;
      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = (rand() - 0.35) * 14.0;
      pos[i * 3 + 2] = Math.sin(angle) * radius;

      const pick = rand() < 0.12 ? palette[3] : palette[Math.floor(rand() * 3)];
      col[i * 3] = pick[0];
      col[i * 3 + 1] = pick[1];
      col[i * 3 + 2] = pick[2];

      size[i] = 1.2 + rand() * 4.2;
      phase[i] = rand() * Math.PI * 2;
      alpha[i] = 0.18 + rand() * 0.42;
    }

    this.ambient = this._createVao(pos, col, size, phase, alpha, this.gl.STATIC_DRAW);
  }

  _initBursts() {
    const n = this.maxBurst;
    this.bPos = new Float32Array(n * 3);
    this.bVel = new Float32Array(n * 3);
    this.bCol = new Float32Array(n * 3);
    this.bSize = new Float32Array(n);
    this.bPhase = new Float32Array(n);
    this.bAlpha = new Float32Array(n);
    this.bLife = new Float32Array(n);
    this.bMaxLife = new Float32Array(n);
    this.cursor = 0;

    this.burst = this._createVao(
      this.bPos,
      this.bCol,
      this.bSize,
      this.bPhase,
      this.bAlpha,
      this.gl.DYNAMIC_DRAW,
    );
  }

  emitBurst(origin, color, count = 75, speed = 3.6, lifeSec = 1.25, sizeBase = 7.0) {
    for (let i = 0; i < count; i++) {
      const idx = this.cursor;
      this.cursor = (this.cursor + 1) % this.maxBurst;

      // Random spherical velocity distribution
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const sp = speed * (0.35 + Math.random() * 0.85);
      this.bPos[idx * 3] = origin[0] + (Math.random() - 0.5) * 0.35;
      this.bPos[idx * 3 + 1] = origin[1] + (Math.random() - 0.5) * 0.35;
      this.bPos[idx * 3 + 2] = origin[2] + (Math.random() - 0.5) * 0.35;

      this.bVel[idx * 3] = Math.sin(phi) * Math.cos(theta) * sp;
      this.bVel[idx * 3 + 1] = Math.cos(phi) * sp * 0.85 + 0.6;
      this.bVel[idx * 3 + 2] = Math.sin(phi) * Math.sin(theta) * sp;

      this.bCol[idx * 3] = color[0];
      this.bCol[idx * 3 + 1] = color[1];
      this.bCol[idx * 3 + 2] = color[2];

      this.bSize[idx] = sizeBase * (0.5 + Math.random() * 1.1);
      this.bPhase[idx] = Math.random() * Math.PI * 2;
      this.bLife[idx] = lifeSec * (0.55 + Math.random() * 0.55);
      this.bMaxLife[idx] = this.bLife[idx];
      this.bAlpha[idx] = 0.95;
    }
  }

  update(dt) {
    let anyAlive = false;
    for (let i = 0; i < this.maxBurst; i++) {
      if (this.bLife[i] <= 0) {
        this.bAlpha[i] = 0;
        continue;
      }
      anyAlive = true;
      this.bLife[i] -= dt;
      const ratio = Math.max(0, this.bLife[i] / Math.max(this.bMaxLife[i], 0.01));
      this.bPos[i * 3] += this.bVel[i * 3] * dt;
      this.bPos[i * 3 + 1] += this.bVel[i * 3 + 1] * dt;
      this.bPos[i * 3 + 2] += this.bVel[i * 3 + 2] * dt;
      // Air drag + subtle buoyancy
      const drag = Math.exp(-dt * 2.2);
      this.bVel[i * 3] *= drag;
      this.bVel[i * 3 + 1] = this.bVel[i * 3 + 1] * drag - dt * 0.6;
      this.bVel[i * 3 + 2] *= drag;
      this.bAlpha[i] = ratio * ratio;
    }

    if (anyAlive) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.burst.bufs.pos);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.bPos);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.burst.bufs.col);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.bCol);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.burst.bufs.size);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.bSize);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.burst.bufs.alpha);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.bAlpha);
    }
  }

  render(viewProj, timeSec, pixelRatio) {
    const gl = this.gl;
    const p = this.core.getProgram('particles');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform1f(u.uTime, timeSec);
    gl.uniform1f(u.uPixelRatio, pixelRatio);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.depthMask(false);

    // Ambient stardust
    gl.uniform1f(u.uDrift, 1.0);
    gl.bindVertexArray(this.ambient.vao);
    gl.drawArrays(gl.POINTS, 0, this.ambientCount);

    // Dynamic FX bursts
    gl.uniform1f(u.uDrift, 0.08);
    gl.bindVertexArray(this.burst.vao);
    gl.drawArrays(gl.POINTS, 0, this.maxBurst);

    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }
}
