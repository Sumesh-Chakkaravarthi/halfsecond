/**
 * HalfSecond Studio — Core WebGL2 Renderer Engine
 *
 * Features:
 *  - Shader compilation cache with automatic uniform reflection
 *  - Multi-pass HDR-like Bloom pipeline (bright-extract -> ping-pong blur -> ACES Filmic composite)
 *  - Offscreen GPU color-ID picking FBO for instant exact 3D hover/click selection
 *  - Crisp canvas-to-texture text billboard sprite generator (retina DPI scaled)
 *  - Full-screen quad + VAO/VBO/Instanced mesh upload helpers
 *  - Context loss/restore resilience and adaptive DPR performance governor
 */

import { SHADER_SOURCES } from './shaders.js';
import { createBillboardQuad, createBox } from './geometry.js';
import { Mat3, Mat4 } from './math.js';

export class WebGLCore {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.onPick = options.onPick || null;
    this.maxDpr = options.maxDpr || 2.0;
    this.bloomEnabled = true;
    this.programs = new Map();
    this.textures = new Map();
    this.normalMat = Mat3.create();
    this.identityMat = Mat4.create();
    this.width = 1;
    this.height = 1;
    this.dpr = 1;
    this.fps = 60;
    this.frameCount = 0;
    this.lastFpsTime = performance.now();
    this.contextLost = false;
    this.supportsFloatFbo = false;

    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error('WebGL2 is required for the HalfSecond 3D interface.');
    }
    this.gl = gl;
    this.supportsFloatFbo = !!gl.getExtension('EXT_color_buffer_float');

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);

    this._compileAllShaders();
    this._createFullscreenQuad();
    this._createBillboardMesh();
    this._createUnitBoxInstanced();
    this.fbos = null;
    this.pickFbo = null;

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
    });
    canvas.addEventListener('webglcontextrestored', () => {
      this.contextLost = false;
      this._compileAllShaders();
      this._createFullscreenQuad();
      this._createBillboardMesh();
      this._createUnitBoxInstanced();
      this.resize(this.canvas.clientWidth, this.canvas.clientHeight);
    });

    this.resize(canvas.clientWidth || window.innerWidth, canvas.clientHeight || window.innerHeight);
  }

  _compileShader(type, source, name) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`GLSL compile error in ${name}: ${log}`);
    }
    return sh;
  }

  _linkProgram(name, vertSrc, fragSrc) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vertSrc, `${name}.vert`);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fragSrc, `${name}.frag`);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error(`GLSL link error in ${name}: ${log}`);
    }
    const uniforms = {};
    const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const info = gl.getActiveUniform(prog, i);
      if (info) {
        uniforms[info.name] = gl.getUniformLocation(prog, info.name);
        if (info.name.endsWith('[0]')) {
          uniforms[info.name.slice(0, -3)] = uniforms[info.name];
        }
      }
    }
    return { program: prog, uniforms };
  }

  _compileAllShaders() {
    this.programs.clear();
    for (const [name, src] of Object.entries(SHADER_SOURCES)) {
      this.programs.set(name, this._linkProgram(name, src.vert, src.frag));
    }
  }

  getProgram(name) {
    return this.programs.get(name);
  }

  _createFullscreenQuad() {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW,
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    this.fsQuad = { vao, vbo };
  }

  _createBillboardMesh() {
    const gl = this.gl;
    const data = createBillboardQuad();
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const pBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const uvBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.uvs, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
    this.billboardMesh = { vao, vertexCount: data.vertexCount };
  }

  _createUnitBoxInstanced() {
    const box = createBox(1, 1, 1);
    this.unitBoxData = box;
  }

  /** Upload indexed geometry {positions, normals, uvs, indices} into a reusable VAO. */
  createMesh(geomData) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const buffers = [];
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geomData.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    buffers.push(posBuf);

    if (geomData.normals) {
      const nBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, nBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geomData.normals, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
      buffers.push(nBuf);
    }

    if (geomData.uvs) {
      const uvBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geomData.uvs, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 0, 0);
      buffers.push(uvBuf);
    }

    let indexCount = 0;
    let indexType = gl.UNSIGNED_SHORT;
    if (geomData.indices) {
      const ebo = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, geomData.indices, gl.STATIC_DRAW);
      buffers.push(ebo);
      indexCount = geomData.indices.length;
      if (geomData.indices instanceof Uint32Array) indexType = gl.UNSIGNED_INT;
    }

    gl.bindVertexArray(null);
    return {
      vao,
      buffers,
      indexCount,
      indexType,
      vertexCount: geomData.vertexCount || geomData.positions.length / 3,
    };
  }

  /** Upload line geometry {positions, colors, vertexCount}. */
  createLineMesh(lineData) {
    const gl = this.gl;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const pBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
    gl.bufferData(gl.ARRAY_BUFFER, lineData.positions, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const cBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cBuf);
    gl.bufferData(gl.ARRAY_BUFFER, lineData.colors, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
    return { vao, pBuf, cBuf, vertexCount: lineData.vertexCount };
  }

  /** Create GPU-instanced unit box batch for high-scale spectrograms & bars. */
  createInstancedBoxes(maxInstances) {
    const gl = this.gl;
    const box = this.unitBoxData;
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);

    const pBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, pBuf);
    gl.bufferData(gl.ARRAY_BUFFER, box.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const nBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, nBuf);
    gl.bufferData(gl.ARRAY_BUFFER, box.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, box.indices, gl.STATIC_DRAW);

    const instPos = new Float32Array(maxInstances * 3);
    const instScale = new Float32Array(maxInstances * 3);
    const instColor = new Float32Array(maxInstances * 4);

    const posInstBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posInstBuf);
    gl.bufferData(gl.ARRAY_BUFFER, instPos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);

    const scaleInstBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, scaleInstBuf);
    gl.bufferData(gl.ARRAY_BUFFER, instScale, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(3, 1);

    const colInstBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, colInstBuf);
    gl.bufferData(gl.ARRAY_BUFFER, instColor, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(4, 1);

    gl.bindVertexArray(null);
    return {
      vao,
      posInstBuf,
      scaleInstBuf,
      colInstBuf,
      instPos,
      instScale,
      instColor,
      maxInstances,
      count: 0,
      indexCount: box.indices.length,
    };
  }

  uploadInstancedBoxes(batch, count) {
    const gl = this.gl;
    batch.count = Math.min(count, batch.maxInstances);
    gl.bindBuffer(gl.ARRAY_BUFFER, batch.posInstBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, batch.instPos.subarray(0, batch.count * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, batch.scaleInstBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, batch.instScale.subarray(0, batch.count * 3));
    gl.bindBuffer(gl.ARRAY_BUFFER, batch.colInstBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, batch.instColor.subarray(0, batch.count * 4));
  }

  /** Render crisp styled canvas text into a reusable WebGL2 billboard texture. */
  createTextTexture(key, text, opts = {}) {
    const existing = this.textures.get(key);
    if (existing && existing.text === text && existing.subtext === (opts.subtext || '') && existing.accent === (opts.accent || '')) {
      return existing;
    }
    const gl = this.gl;
    const width = opts.width || 512;
    const height = opts.height || 160;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);

    const accent = opts.accent || '#8ef4cf';
    const bg = opts.bg || 'rgba(7, 22, 31, 0.78)';
    const drawCard = opts.card !== false;

    if (drawCard) {
      const r = 18;
      ctx.fillStyle = bg;
      ctx.strokeStyle = accent;
      ctx.lineWidth = opts.borderWidth || 3;
      ctx.beginPath();
      ctx.roundRect(10, 10, width - 20, height - 20, r);
      ctx.fill();
      ctx.stroke();
    }

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const mainFont = opts.font || `700 ${opts.fontSize || 54}px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`;
    ctx.font = mainFont;
    ctx.fillStyle = opts.color || '#f2f5f3';

    if (opts.subtext) {
      ctx.fillText(text, width * 0.5, height * 0.42);
      ctx.font = opts.subFont || `600 ${opts.subFontSize || 24}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.fillStyle = accent;
      ctx.fillText(opts.subtext, width * 0.5, height * 0.72);
    } else {
      ctx.fillText(text, width * 0.5, height * 0.52);
    }

    const tex = existing ? existing.tex : gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

    const record = { tex, width, height, text, subtext: opts.subtext || '', accent };
    this.textures.set(key, record);
    return record;
  }

  _createColorTarget(w, h, useFloat) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (useFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  _disposeFbos() {
    const gl = this.gl;
    if (this.fbos) {
      [this.fbos.scene, this.fbos.bright, this.fbos.blurA, this.fbos.blurB].forEach((f) => {
        if (!f) return;
        gl.deleteFramebuffer(f.fbo);
        gl.deleteTexture(f.tex);
        if (f.depth) gl.deleteRenderbuffer(f.depth);
      });
    }
    if (this.pickFbo) {
      gl.deleteFramebuffer(this.pickFbo.fbo);
      gl.deleteTexture(this.pickFbo.tex);
      gl.deleteRenderbuffer(this.pickFbo.depth);
    }
  }

  _allocateFbos(w, h) {
    const gl = this.gl;
    this._disposeFbos();
    const useFloat = this.supportsFloatFbo;
    const makeFbo = (fw, fh, withDepth) => {
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      const tex = this._createColorTarget(fw, fh, useFloat);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      let depth = null;
      if (withDepth) {
        depth = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, fw, fh);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      }
      return { fbo, tex, depth, w: fw, h: fh };
    };

    const bw = Math.max(1, Math.floor(w * 0.5));
    const bh = Math.max(1, Math.floor(h * 0.5));
    this.fbos = {
      scene: makeFbo(w, h, true),
      bright: makeFbo(bw, bh, false),
      blurA: makeFbo(bw, bh, false),
      blurB: makeFbo(bw, bh, false),
    };

    // Half-res crisp GPU object-picking FBO
    const pw = Math.max(1, Math.floor(w * 0.5));
    const ph = Math.max(1, Math.floor(h * 0.5));
    const pFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, pFbo);
    const pTex = this._createColorTarget(pw, ph, false);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pTex, 0);
    const pDepth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, pDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, pw, ph);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, pDepth);
    this.pickFbo = { fbo: pFbo, tex: pTex, depth: pDepth, w: pw, h: ph };

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  resize(cssWidth, cssHeight) {
    const dpr = Math.min(window.devicePixelRatio || 1, this.maxDpr);
    this.dpr = dpr;
    this.width = Math.max(2, Math.floor(cssWidth * dpr));
    this.height = Math.max(2, Math.floor(cssHeight * dpr));
    if (this.canvas.width !== this.width || this.canvas.height !== this.height) {
      this.canvas.width = this.width;
      this.canvas.height = this.height;
      this._allocateFbos(this.width, this.height);
    }
  }

  beginScenePass() {
    const gl = this.gl;
    if (this.bloomEnabled && this.fbos) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.scene.fbo);
      gl.viewport(0, 0, this.fbos.scene.w, this.fbos.scene.h);
    } else {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.width, this.height);
    }
    gl.clearColor(0.024, 0.066, 0.094, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  endScenePassWithBloom(timeSec, opts = {}) {
    const gl = this.gl;
    if (!this.bloomEnabled || !this.fbos) return;

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.fsQuad.vao);

    // 1. Bright extract
    const ext = this.getProgram('bloomExtract');
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.bright.fbo);
    gl.viewport(0, 0, this.fbos.bright.w, this.fbos.bright.h);
    gl.useProgram(ext.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
    gl.uniform1i(ext.uniforms.uSceneTex, 0);
    gl.uniform1f(ext.uniforms.uThreshold, opts.threshold ?? 0.68);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    // 2. Separable Gaussian blur ping-pong (2 passes = silky wide glow)
    const blur = this.getProgram('gaussianBlur');
    gl.useProgram(blur.program);
    gl.uniform1i(blur.uniforms.uTex, 0);
    const dx = 1.4 / this.fbos.blurA.w;
    const dy = 1.4 / this.fbos.blurA.h;

    for (let pass = 0; pass < 2; pass++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.blurA.fbo);
      gl.bindTexture(gl.TEXTURE_2D, pass === 0 ? this.fbos.bright.tex : this.fbos.blurB.tex);
      gl.uniform2f(blur.uniforms.uDir, dx * (pass + 1), 0);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbos.blurB.fbo);
      gl.bindTexture(gl.TEXTURE_2D, this.fbos.blurA.tex);
      gl.uniform2f(blur.uniforms.uDir, 0, dy * (pass + 1));
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    // 3. ACES Filmic composite to screen
    const comp = this.getProgram('composite');
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(comp.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.scene.tex);
    gl.uniform1i(comp.uniforms.uSceneTex, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.fbos.blurB.tex);
    gl.uniform1i(comp.uniforms.uBloomTex, 1);
    gl.uniform1f(comp.uniforms.uBloomStrength, opts.strength ?? 0.56);
    gl.uniform1f(comp.uniforms.uExposure, opts.exposure ?? 1.08);
    gl.uniform1f(comp.uniforms.uVignette, opts.vignette ?? 0.62);
    gl.uniform1f(comp.uniforms.uTime, timeSec);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    gl.bindVertexArray(null);
    gl.enable(gl.DEPTH_TEST);

    // Update live FPS telemetry
    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsTime >= 600) {
      this.fps = Math.round((this.frameCount * 1000) / (now - this.lastFpsTime));
      this.frameCount = 0;
      this.lastFpsTime = now;
    }
  }

  drawBackdrop(timeSec, mouseNorm, energy = 0.35, accent = [0.0, 0.72, 0.62]) {
    const gl = this.gl;
    const p = this.getProgram('backdrop');
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.useProgram(p.program);
    gl.uniform1f(p.uniforms.uTime, timeSec);
    gl.uniform2f(p.uniforms.uResolution, this.width, this.height);
    gl.uniform3f(p.uniforms.uColorA, 0.018, 0.052, 0.075);
    gl.uniform3f(p.uniforms.uColorB, 0.048, 0.132, 0.172);
    gl.uniform3f(p.uniforms.uAccent, accent[0], accent[1], accent[2]);
    gl.uniform2f(p.uniforms.uMouse, mouseNorm[0], mouseNorm[1]);
    gl.uniform1f(p.uniforms.uEnergy, energy);
    gl.bindVertexArray(this.fsQuad.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
  }

  drawPbrMesh(mesh, modelMat, viewProj, camPos, mat, lights, timeSec) {
    const gl = this.gl;
    const p = this.getProgram('pbr');
    const u = p.uniforms;
    Mat3.normalFromMat4(this.normalMat, modelMat);

    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uModel, false, modelMat);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniformMatrix3fv(u.uNormalMatrix, false, this.normalMat);
    gl.uniform3fv(u.uCamPos, camPos);
    gl.uniform3fv(u.uBaseColor, mat.color || [0.14, 0.25, 0.30]);
    gl.uniform3fv(u.uEmissive, mat.emissive || [0, 0, 0]);
    gl.uniform1f(u.uEmissiveStrength, mat.emissiveStrength ?? 0.0);
    gl.uniform1f(u.uMetallic, mat.metallic ?? 0.45);
    gl.uniform1f(u.uRoughness, mat.roughness ?? 0.38);
    gl.uniform1f(u.uOpacity, mat.opacity ?? 1.0);
    gl.uniform1f(u.uGridStrength, mat.gridStrength ?? 0.0);
    gl.uniform1f(u.uRimStrength, mat.rimStrength ?? 0.45);
    gl.uniform3fv(u.uRimColor, mat.rimColor || [0.55, 0.95, 0.81]);
    gl.uniform1f(u.uTime, timeSec);
    gl.uniform1f(u.uHighlight, mat.highlight ?? 0.0);

    gl.uniform3fv(u.uKeyDir, lights.keyDir);
    gl.uniform3fv(u.uKeyColor, lights.keyColor);
    gl.uniform3fv(u.uLightPos0, lights.pos0);
    gl.uniform3fv(u.uLightColor0, lights.col0);
    gl.uniform3fv(u.uLightPos1, lights.pos1);
    gl.uniform3fv(u.uLightColor1, lights.col1);

    const isTrans = (mat.opacity ?? 1.0) < 0.999;
    if (isTrans) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
    }
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, mesh.indexType, 0);
    gl.bindVertexArray(null);
    if (isTrans) {
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
  }

  drawGlassLens(mesh, modelMat, viewProj, camPos, tint, timeSec, opacity = 0.22, pulse = 0.5) {
    const gl = this.gl;
    const p = this.getProgram('glassLens');
    const u = p.uniforms;
    Mat3.normalFromMat4(this.normalMat, modelMat);
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uModel, false, modelMat);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniformMatrix3fv(u.uNormalMatrix, false, this.normalMat);
    gl.uniform3fv(u.uCamPos, camPos);
    gl.uniform3fv(u.uTint, tint);
    gl.uniform1f(u.uTime, timeSec);
    gl.uniform1f(u.uOpacity, opacity);
    gl.uniform1f(u.uPulse, pulse);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, mesh.indexType, 0);
    gl.bindVertexArray(null);
    gl.enable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  drawWaveformRibbon(mesh, modelMat, viewProj, params) {
    const gl = this.gl;
    const p = this.getProgram('waveformRibbon');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uModel, false, modelMat);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform1f(u.uTime, params.time);
    gl.uniform1f(u.uAmplitude, params.amplitude ?? 1.0);
    gl.uniform1f(u.uFreq, params.freq ?? 36.0);
    gl.uniform1f(u.uSeed, params.seed ?? 0.0);
    gl.uniform1f(u.uLiveEnergy, params.liveEnergy ?? 0.0);
    gl.uniform1fv(u.uSamples, params.samples);
    gl.uniform1fv(u.uLossMask, params.lossMask);
    gl.uniform3fv(u.uColorIntact, params.colorIntact || [0.06, 0.62, 0.68]);
    gl.uniform3fv(u.uColorPeak, params.colorPeak || [0.56, 0.96, 0.81]);
    gl.uniform3fv(u.uColorLoss, params.colorLoss || [0.96, 0.56, 0.08]);
    gl.uniform1f(u.uOpacity, params.opacity ?? 0.9);
    gl.uniform1f(u.uWindowLo, params.windowLo ?? -1);
    gl.uniform1f(u.uWindowHi, params.windowHi ?? -1);
    gl.uniform3fv(u.uWindowColor, params.windowColor || [0.56, 0.96, 0.81]);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);
    gl.depthMask(false);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, mesh.indexType, 0);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
  }

  drawInstancedBoxes(batch, viewProj, camPos, keyDir, timeSec) {
    if (!batch.count) return;
    const gl = this.gl;
    const p = this.getProgram('instancedBar');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform3fv(u.uCamPos, camPos);
    gl.uniform3fv(u.uKeyDir, keyDir);
    gl.uniform1f(u.uTime, timeSec);
    gl.bindVertexArray(batch.vao);
    gl.drawElementsInstanced(gl.TRIANGLES, batch.indexCount, gl.UNSIGNED_SHORT, 0, batch.count);
    gl.bindVertexArray(null);
  }

  drawArcBeam(mesh, viewProj, color, timeSec, speed = 0.65, strength = 1.0, opacity = 0.85, modelMat = null) {
    const gl = this.gl;
    const p = this.getProgram('arcBeam');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uModel, false, modelMat || this.identityMat);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform3fv(u.uColor, color);
    gl.uniform1f(u.uTime, timeSec);
    gl.uniform1f(u.uSpeed, speed);
    gl.uniform1f(u.uStrength, strength);
    gl.uniform1f(u.uOpacity, opacity);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(mesh.vao);
    gl.drawElements(gl.TRIANGLES, mesh.indexCount, mesh.indexType, 0);
    gl.bindVertexArray(null);
    gl.enable(gl.CULL_FACE);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  drawLines(lineMesh, viewProj, camPos, opacity = 0.45, fadeDist = 34.0, modelMat = null) {
    const gl = this.gl;
    const p = this.getProgram('holoLine');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uModel, false, modelMat || this.identityMat);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform3fv(u.uCamPos, camPos);
    gl.uniform1f(u.uOpacity, opacity);
    gl.uniform1f(u.uFadeDist, fadeDist);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.bindVertexArray(lineMesh.vao);
    gl.drawArrays(gl.LINES, 0, lineMesh.vertexCount);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  drawBillboard(texRecord, center, sizeW, sizeH, viewProj, camRight, camUp, opacity = 1.0, tint = [1, 1, 1]) {
    const gl = this.gl;
    const p = this.getProgram('billboard');
    const u = p.uniforms;
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    gl.uniform3fv(u.uCenter, center);
    gl.uniform2f(u.uSize, sizeW, sizeH);
    gl.uniform3fv(u.uCamRight, camRight);
    gl.uniform3fv(u.uCamUp, camUp);
    gl.uniform1f(u.uOpacity, opacity);
    gl.uniform3fv(u.uTint, tint);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, texRecord.tex);
    gl.uniform1i(u.uTex, 0);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.bindVertexArray(this.billboardMesh.vao);
    gl.drawArrays(gl.TRIANGLES, 0, this.billboardMesh.vertexCount);
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  /** Execute offscreen GPU object-ID picking at CSS coordinates (clientX, clientY relative to canvas). */
  pickAt(localX, localY, viewProj, pickables) {
    if (!this.pickFbo || !pickables.length) return null;
    const gl = this.gl;
    const pf = this.pickFbo;
    gl.bindFramebuffer(gl.FRAMEBUFFER, pf.fbo);
    gl.viewport(0, 0, pf.w, pf.h);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.BLEND);

    const p = this.getProgram('pick');
    gl.useProgram(p.program);
    gl.uniformMatrix4fv(p.uniforms.uViewProj, false, viewProj);

    for (let i = 0; i < pickables.length; i++) {
      const item = pickables[i];
      const id = i + 1;
      const r = ((id >> 16) & 255) / 255;
      const g = ((id >> 8) & 255) / 255;
      const b = (id & 255) / 255;
      gl.uniformMatrix4fv(p.uniforms.uModel, false, item.modelMat);
      gl.uniform3f(p.uniforms.uPickColor, r, g, b);
      gl.bindVertexArray(item.mesh.vao);
      gl.drawElements(gl.TRIANGLES, item.mesh.indexCount, item.mesh.indexType, 0);
    }
    gl.bindVertexArray(null);

    const rect = this.canvas.getBoundingClientRect();
    const px = Math.floor((localX / Math.max(rect.width, 1)) * pf.w);
    const py = Math.floor(((rect.height - localY) / Math.max(rect.height, 1)) * pf.h);
    const pixel = new Uint8Array(4);
    gl.readPixels(
      Math.max(0, Math.min(pf.w - 1, px)),
      Math.max(0, Math.min(pf.h - 1, py)),
      1,
      1,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      pixel,
    );
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);

    const pickedId = (pixel[0] << 16) | (pixel[1] << 8) | pixel[2];
    if (pickedId <= 0 || pickedId > pickables.length) return null;
    return pickables[pickedId - 1].meta;
  }

  dispose() {
    this._disposeFbos();
    const gl = this.gl;
    for (const rec of this.textures.values()) gl.deleteTexture(rec.tex);
    for (const p of this.programs.values()) gl.deleteProgram(p.program);
    this.textures.clear();
    this.programs.clear();
  }
}
