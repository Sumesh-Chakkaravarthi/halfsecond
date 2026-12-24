/**
 * HalfSecond Studio — Real-Time WebGL2 GPU Diagnostics & Quality Governor Drawer
 * Toggle with hotkey `G` or Command Palette. Shows live frame-time sparkline,
 * WebGL2 renderer info, DPR scaling, HDR bloom pass toggle, and quality presets.
 */

export class GpuDiagnosticsOverlay {
  constructor(core, onQualityChange) {
    this.core = core;
    this.onQualityChange = onQualityChange;
    this.visible = false;
    this.frameTimes = new Float32Array(60);
    this.cursor = 0;
    this.lastStamp = performance.now();
    this.el = null;
    this._build();
  }

  _build() {
    const gl = this.core.gl;
    const dbgExt = gl.getExtension('WEBGL_debug_renderer_info');
    const gpuName = dbgExt ? gl.getParameter(dbgExt.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);

    const box = document.createElement('aside');
    box.id = 'gpu-diag-overlay';
    box.hidden = true;
    box.style.cssText = 'position:fixed;top:70px;right:16px;z-index:45;width:296px;pointer-events:auto;';
    box.innerHTML = `
      <div class="glass-card cyan" style="padding:12px 13px;">
        <div class="card-header">
          <span class="card-title mono" style="font-size:11.5px;">GPU / WebGL2 Telemetry</span>
          <button type="button" class="btn-sm btn-ghost" id="gpu-close" style="padding:2px 6px;">✕</button>
        </div>
        <div class="tiny mono muted" style="word-break:break-word;">${String(gpuName).slice(0, 72)}</div>
        <div class="grid-3">
          <div class="kpi-tile" style="padding:6px 8px;"><span class="kpi-label">FPS</span><span class="kpi-val accent" id="gd-fps" style="font-size:15px;">60</span></div>
          <div class="kpi-tile" style="padding:6px 8px;"><span class="kpi-label">Frame</span><span class="kpi-val" id="gd-ms" style="font-size:15px;">16.6</span></div>
          <div class="kpi-tile" style="padding:6px 8px;"><span class="kpi-label">DPR</span><span class="kpi-val cyan" id="gd-dpr" style="font-size:15px;">${this.core.dpr.toFixed(1)}</span></div>
        </div>
        <div class="chart-box" style="padding:4px;"><svg id="gd-spark" viewBox="0 0 250 48" style="height:48px;"><polyline id="gd-line" fill="none" stroke="#8ef4cf" stroke-width="1.8" points="" /></svg></div>
        <div class="tiny mono secondary" id="gd-meta">Shaders: ${this.core.programs.size} · FloatFBO: ${this.core.supportsFloatFbo ? 'YES' : 'NO'} · Viewport: ${this.core.width}×${this.core.height}</div>
        <div class="flex-between">
          <button type="button" class="btn-sm" data-q="ultra">Ultra</button>
          <button type="button" class="btn-sm btn-primary" data-q="balanced">Balanced</button>
          <button type="button" class="btn-sm btn-ghost" data-q="low">Low</button>
        </div>
      </div>
    `;
    document.body.appendChild(box);
    this.el = box;

    box.querySelector('#gpu-close')?.addEventListener('click', () => this.toggle(false));
    box.querySelectorAll('[data-q]').forEach((b) => {
      b.addEventListener('click', () => {
        const mode = b.dataset.q;
        if (mode === 'ultra') { this.core.maxDpr = 2.0; this.core.bloomEnabled = true; }
        else if (mode === 'balanced') { this.core.maxDpr = 1.5; this.core.bloomEnabled = true; }
        else { this.core.maxDpr = 1.0; this.core.bloomEnabled = false; }
        this.core.resize(window.innerWidth, window.innerHeight);
        if (this.onQualityChange) this.onQualityChange(mode);
      });
    });
  }

  toggle(force) {
    this.visible = typeof force === 'boolean' ? force : !this.visible;
    this.el.hidden = !this.visible;
  }

  tick(nowMs) {
    const dtMs = Math.max(0.5, Math.min(100, nowMs - this.lastStamp));
    this.lastStamp = nowMs;
    this.frameTimes[this.cursor] = dtMs;
    this.cursor = (this.cursor + 1) % this.frameTimes.length;
    if (!this.visible) return;

    const fpsEl = this.el.querySelector('#gd-fps');
    const msEl = this.el.querySelector('#gd-ms');
    const dprEl = this.el.querySelector('#gd-dpr');
    const line = this.el.querySelector('#gd-line');
    const meta = this.el.querySelector('#gd-meta');

    if (fpsEl) fpsEl.textContent = String(this.core.fps);
    if (msEl) msEl.textContent = dtMs.toFixed(1);
    if (dprEl) dprEl.textContent = this.core.dpr.toFixed(1);
    if (meta) meta.textContent = `Shaders: ${this.core.programs.size} · FloatFBO: ${this.core.supportsFloatFbo ? 'YES' : 'NO'} · ${this.core.width}×${this.core.height}`;

    if (line) {
      const pts = [];
      const n = this.frameTimes.length;
      for (let i = 0; i < n; i++) {
        const val = this.frameTimes[(this.cursor + i) % n];
        const x = (i / (n - 1)) * 250;
        const y = 46 - Math.min(1, val / 40) * 42;
        pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      }
      line.setAttribute('points', pts.join(' '));
    }
  }
}
