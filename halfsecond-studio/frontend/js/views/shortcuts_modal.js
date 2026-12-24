/**
 * HalfSecond Studio — Interactive Keyboard Shortcuts & Architecture Reference Modal
 * Opened with `?` key or Command Palette.
 */

const SHORTCUT_GROUPS = [
  {
    title: 'Navigation & Scenes',
    items: [
      ['1 – 8', 'Switch between 3D scenes (Overview → Codec Lab)'],
      ['⌘K / /', 'Open Command Palette for instant jumps'],
      ['F', 'Toggle Zen 3D viewport mode (hide all HUD panels)'],
      ['G', 'Toggle live GPU / WebGL2 Telemetry monitor'],
      ['?', 'Open this Shortcuts & Controls reference'],
    ],
  },
  {
    title: '3D Camera & Audio',
    items: [
      ['Drag', 'Orbit camera around active acoustic monument'],
      ['Shift + Drag', 'Pan camera target laterally'],
      ['Ctrl + Wheel / Pinch', 'Smooth spring-damped zoom in/out'],
      ['R', 'Reset camera to scene hero shot'],
      ['M', 'Mute / unmute Web Audio cues & playback'],
    ],
  },
  {
    title: 'Replay Lab Shortcuts',
    items: [
      ['← / →', 'Step previous / next paired diagnostic call'],
      ['Click 3D Pillar', 'Directly pick a digit slot via GPU color-ID raycasting'],
    ],
  },
];

export class ShortcutsModal {
  constructor() {
    this.backdrop = null;
    this._build();
  }

  _build() {
    const el = document.createElement('div');
    el.className = 'modal-backdrop';
    el.id = 'help-backdrop';
    el.hidden = true;
    const cols = SHORTCUT_GROUPS.map((g) => `
      <div class="glass-card" style="padding:12px;">
        <span class="eyebrow">${g.title}</span>
        <div style="display:flex;flex-direction:column;gap:6px;">
          ${g.items.map(([k, desc]) => `
            <div class="flex-between tiny" style="gap:10px;">
              <kbd>${k}</kbd>
              <span class="secondary" style="text-align:right;flex:1;">${desc}</span>
            </div>
          `).join('')}
        </div>
      </div>
    `).join('');

    el.innerHTML = `
      <div class="cmdk-dialog" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts" style="width:min(680px,94vw);">
        <div class="flex-between" style="padding:14px 18px;border-bottom:1px solid var(--border-subtle);">
          <div>
            <span class="eyebrow">Controls &amp; Navigation</span>
            <h2>HalfSecond Studio Shortcuts</h2>
          </div>
          <button type="button" class="btn-sm btn-ghost" id="help-close">Close ESC</button>
        </div>
        <div style="padding:16px 18px;display:flex;flex-direction:column;gap:10px;">
          ${cols}
          <p class="tiny muted" style="text-align:center;">
            Zero external CDNs · Zero build step · Local WebGL2 + GLSL ES 3.00 · All starter scores SIMULATED ONLY
          </p>
        </div>
      </div>
    `;
    document.body.appendChild(el);
    this.backdrop = el;
    el.addEventListener('click', (e) => { if (e.target === el) this.close(); });
    el.querySelector('#help-close')?.addEventListener('click', () => this.close());
  }

  open() { this.backdrop.hidden = false; }
  close() { this.backdrop.hidden = true; }
  toggle() { this.backdrop.hidden = !this.backdrop.hidden; }
}
