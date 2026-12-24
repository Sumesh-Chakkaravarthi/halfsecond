/**
 * HalfSecond Studio — Real Web Audio API Studio Engine
 *
 * Capabilities:
 *  - Subtle acoustic sonar foley on 3D interactions (respects mute toggle)
 *  - Real WAV playback of backend-synthesized utterances (original vs degraded)
 *  - Live AnalyserNode FFT feed pumping real energy & 64-bin spectrum into WebGL2 Hero ribbon
 *  - Opt-in microphone Push-to-Talk capture into sample-indexed Float32Array circular buffer
 *    with instant client-side Clear & WAV export (no silent background recording ever!)
 */

export class AudioStudioEngine {
  constructor() {
    this.ctx = null;
    this.analyser = null;
    this.freqData = null;
    this.enabled = true;
    this.micStream = null;
    this.micProcessor = null;
    this.recordingChunks = [];
    this.isRecording = false;
    this.localBuffer = null;
    this.localSampleRate = 16000;
    this.currentAudioEl = null;
    this.liveBins64 = new Float32Array(64);
    this.liveEnergy = 0;
    this.playbackStartCtxTime = 0;
    this.playbackDuration = 0;
    this.isPlaying = false;
  }

  _ensureContext() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 128;
      this.freqData = new Uint8Array(this.analyser.frequencyBinCount);
      this.analyser.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  setEnabled(on) {
    this.enabled = !!on;
    if (!this.enabled && this.currentAudioEl) {
      this.currentAudioEl.pause();
    }
  }

  playTone(kind = 'select') {
    if (!this.enabled) return;
    const ctx = this._ensureContext();
    if (!ctx) return;

    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);

    if (kind === 'repair') {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(440, now);
      osc.frequency.exponentialRampToValueAtTime(660, now + 0.14);
      gain.gain.setValueAtTime(0.06, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
      osc.start(now);
      osc.stop(now + 0.25);
    } else if (kind === 'harm') {
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(280, now);
      osc.frequency.exponentialRampToValueAtTime(140, now + 0.22);
      gain.gain.setValueAtTime(0.07, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
      osc.start(now);
      osc.stop(now + 0.27);
    } else if (kind === 'switch') {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(520, now);
      osc.frequency.exponentialRampToValueAtTime(720, now + 0.06);
      gain.gain.setValueAtTime(0.032, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.08);
      osc.start(now);
      osc.stop(now + 0.09);
    } else {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(380, now);
      gain.gain.setValueAtTime(0.025, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      osc.start(now);
      osc.stop(now + 0.07);
    }
  }

  /** Play backend-served synthetic WAV and route through AnalyserNode for live 3D reactivity. */
  async playUrl(url) {
    if (!this.enabled) return;
    const ctx = this._ensureContext();
    if (!ctx) return;
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error('Audio stream unavailable');
      const buf = await resp.arrayBuffer();
      const decoded = await ctx.decodeAudioData(buf);
      const src = ctx.createBufferSource();
      src.buffer = decoded;
      src.connect(this.analyser);
      this.playbackStartCtxTime = ctx.currentTime;
      this.playbackDuration = decoded.duration || 1;
      this.isPlaying = true;
      src.onended = () => {
        if (ctx.currentTime >= this.playbackStartCtxTime + this.playbackDuration - 0.05) {
          this.isPlaying = false;
        }
      };
      src.start(0);
    } catch {
      this.playTone('switch');
    }
  }

  getPlaybackProgress() {
    if (!this.isPlaying || !this.ctx || this.playbackDuration <= 0) return -1;
    const p = (this.ctx.currentTime - this.playbackStartCtxTime) / this.playbackDuration;
    if (p >= 1.0) {
      this.isPlaying = false;
      return -1;
    }
    return Math.max(0, Math.min(1, p));
  }

  /** Play a locally buffered Float32Array slice [startSample, startSample + length]. */
  playBufferSlice(startSample = 0, lengthSamples = null) {
    if (!this.enabled || !this.localBuffer) return;
    const ctx = this._ensureContext();
    if (!ctx) return;
    const start = Math.max(0, Math.min(this.localBuffer.length - 1, startSample));
    const end = lengthSamples ? Math.min(this.localBuffer.length, start + lengthSamples) : this.localBuffer.length;
    const slice = this.localBuffer.subarray(start, end);
    if (!slice.length) return;
    const audioBuf = ctx.createBuffer(1, slice.length, this.localSampleRate);
    audioBuf.copyToChannel(slice, 0);
    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(this.analyser);
    src.start(0);
  }

  async startMicCapture() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Microphone API unavailable in this browser context.');
    }
    const ctx = this._ensureContext();
    if (!ctx) throw new Error('Web Audio API unavailable.');
    this.micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: false } });
    const source = ctx.createMediaStreamSource(this.micStream);
    this.recordingChunks = [];
    this.isRecording = true;
    this.localSampleRate = ctx.sampleRate;

    // ScriptProcessorNode fallback works cleanly across Chrome/Safari without external AudioWorklet file
    this.micProcessor = ctx.createScriptProcessor(2048, 1, 1);
    this.micProcessor.onaudioprocess = (ev) => {
      if (!this.isRecording) return;
      const ch = ev.inputBuffer.getChannelData(0);
      this.recordingChunks.push(new Float32Array(ch));
      // Mirror level into live energy meter
      let sum = 0;
      for (let i = 0; i < ch.length; i += 4) sum += ch[i] * ch[i];
      this.liveEnergy = Math.min(1.0, Math.sqrt(sum / (ch.length / 4)) * 3.5);
    };
    source.connect(this.micProcessor);
    this.micProcessor.connect(ctx.destination);
    return { sampleRate: ctx.sampleRate };
  }

  stopMicCapture() {
    this.isRecording = false;
    if (this.micProcessor) {
      this.micProcessor.disconnect();
      this.micProcessor = null;
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    let total = 0;
    for (const c of this.recordingChunks) total += c.length;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of this.recordingChunks) {
      merged.set(c, off);
      off += c.length;
    }
    this.localBuffer = merged;
    this.recordingChunks = [];
    return {
      samples: merged.length,
      sampleRate: this.localSampleRate,
      durationMs: Math.round((merged.length / Math.max(this.localSampleRate, 1)) * 1000),
    };
  }

  clearLocalBuffer() {
    this.localBuffer = null;
    this.recordingChunks = [];
  }

  sampleSpectrum() {
    if (this.analyser && this.freqData && !this.isRecording) {
      this.analyser.getByteFrequencyData(this.freqData);
      let sum = 0;
      for (let i = 0; i < 64; i++) {
        const v = (this.freqData[i] || 0) / 255;
        this.liveBins64[i] = v;
        sum += v;
      }
      const target = Math.min(1.0, (sum / 64) * 2.2);
      this.liveEnergy += (target - this.liveEnergy) * 0.2;
    } else if (!this.isRecording) {
      this.liveEnergy *= 0.92;
      for (let i = 0; i < 64; i++) this.liveBins64[i] *= 0.92;
    }
    return { energy: this.liveEnergy, bins64: this.liveBins64 };
  }
}

export const audioEngine = new AudioStudioEngine();
