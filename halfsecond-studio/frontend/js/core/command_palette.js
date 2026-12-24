/**
 * HalfSecond Studio — Command Palette (Cmd+K / /) & Global Keyboard Shortcuts
 */

import { showToast, store } from './store.js';

export class CommandPalette {
  constructor(commands = []) {
    this.commands = commands;
    this.backdrop = document.getElementById('cmdk-backdrop');
    this.input = document.getElementById('cmdk-input');
    this.results = document.getElementById('cmdk-results');
    this.activeIdx = 0;
    this.filtered = [...commands];
    this._bind();
  }

  _bind() {
    this.backdrop?.addEventListener('click', (e) => {
      if (e.target === this.backdrop) this.close();
    });
    this.input?.addEventListener('input', () => {
      this.activeIdx = 0;
      this.render();
    });
    this.input?.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        this.activeIdx = (this.activeIdx + 1) % Math.max(1, this.filtered.length);
        this.render();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        this.activeIdx = (this.activeIdx - 1 + this.filtered.length) % Math.max(1, this.filtered.length);
        this.render();
      } else if (e.key === 'Enter' && this.filtered[this.activeIdx]) {
        e.preventDefault();
        const cmd = this.filtered[this.activeIdx];
        this.close();
        cmd.run();
      } else if (e.key === 'Escape') {
        this.close();
      }
    });
  }

  open() {
    if (!this.backdrop) return;
    this.backdrop.hidden = false;
    this.input.value = '';
    this.activeIdx = 0;
    this.render();
    window.requestAnimationFrame(() => this.input.focus());
  }

  close() {
    if (!this.backdrop) return;
    this.backdrop.hidden = true;
  }

  toggle() {
    if (this.backdrop?.hidden) this.open();
    else this.close();
  }

  render() {
    const q = (this.input?.value || '').trim().toLowerCase();
    this.filtered = this.commands.filter((c) => !q || c.label.toLowerCase().includes(q) || (c.group || '').toLowerCase().includes(q));
    if (!this.filtered.length) {
      this.results.innerHTML = '<div class="muted tiny" style="padding:14px;text-align:center;">No matching commands.</div>';
      return;
    }
    this.results.innerHTML = this.filtered.map((c, i) => `
      <button type="button" class="cmdk-item ${i === this.activeIdx ? 'active' : ''}" data-idx="${i}">
        <span>${c.label}</span>
        <span class="mono muted tiny">${c.shortcut || c.group || ''}</span>
      </button>
    `).join('');
    this.results.querySelectorAll('.cmdk-item').forEach((btn) => {
      btn.addEventListener('click', () => {
        const idx = Number(btn.dataset.idx);
        const cmd = this.filtered[idx];
        this.close();
        if (cmd) cmd.run();
      });
    });
  }
}

/** Guided 45-second interactive story tour mirroring Blueprint page 10. */
export class StoryTourController {
  constructor(switchView, sceneHero, onStop) {
    this.switchView = switchView;
    this.sceneHero = sceneHero;
    this.onStop = onStop;
    this.timer = null;
    this.running = false;
  }

  start() {
    if (this.running) {
      this.stop();
      return;
    }
    this.running = true;
    const steps = [
      { delay: 0, msg: '00–08 s · One broken word ruins a dispatch order.', fn: () => { this.switchView('hero'); this.sceneHero.setQueryField('boxes'); } },
      { delay: 4200, msg: 'Keep the audio fixed — switch question to "Which gate?"', fn: () => { this.sceneHero.setQueryField('gate'); } },
      { delay: 8400, msg: '08–22 s · Inspect a real −1 harm regression inside Replay Lab 3D.', fn: () => { store.set({ replayFilter: 'harm' }); this.switchView('replay'); } },
      { delay: 14500, msg: 'Inside the PyTorch 2L × 4H Query-Conditioned Temporal Transformer.', fn: () => { this.switchView('architecture'); } },
      { delay: 20500, msg: '22–34 s · Live Push-to-Talk client buffer, 1-req limit & RFC 7587 byte math.', fn: () => { this.switchView('dispatch'); } },
      { delay: 26500, msg: '34–45 s · Fixed-budget metrics, 10 seeds & paired speaker CIs.', fn: () => { this.switchView('evaluation'); } },
      { delay: 33000, msg: '8-week build helix & 17-reference prior-art constellation.', fn: () => { this.switchView('roadmap'); } },
    ];
    this.timers = steps.map((st) => window.setTimeout(() => {
      if (!this.running) return;
      st.fn();
      showToast(st.msg, 'info', 4200);
    }, st.delay));
    this.timers.push(window.setTimeout(() => this.stop(), 38500));
  }

  stop() {
    this.running = false;
    if (this.timers) this.timers.forEach((t) => window.clearTimeout(t));
    this.timers = [];
    if (this.onStop) this.onStop();
  }
}
