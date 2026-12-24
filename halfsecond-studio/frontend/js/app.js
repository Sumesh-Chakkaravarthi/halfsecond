/**
 * HalfSecond Studio — Main Application Orchestrator
 * Boots WebGL2 engine, mounts all 6 interactive 3D scenes + 7 HUD views,
 * hydrates live FastAPI/PyTorch state (or offline snapshot fallback), runs the
 * 60 fps render loop with HDR bloom & GPU object picking, and binds hotkeys.
 */

import { api } from './core/api_client.js';
import { audioEngine } from './core/audio_engine.js';
import { CommandPalette, StoryTourController } from './core/command_palette.js';
import { showToast, store } from './core/store.js';
import { GpuDiagnosticsOverlay } from './core/webgl_diagnostics.js';

import { CameraRig } from './engine3d/camera_rig.js';
import { ParticleSystem } from './engine3d/particles.js';
import { WebGLCore } from './engine3d/webgl_core.js';
import { HeroScene } from './engine3d/scene_hero.js';
import { ReplayScene } from './engine3d/scene_replay.js';
import { TransformerScene } from './engine3d/scene_transformer.js';
import { EvalScene } from './engine3d/scene_eval.js';
import { DispatchScene } from './engine3d/scene_dispatch.js';
import { RoadmapScene } from './engine3d/scene_roadmap.js';
import { CodecScene } from './engine3d/scene_codec.js';
import { AmbientBeaconRig, ShockwaveManager, SonarFloorPulse } from './engine3d/scene_effects.js';

import { HeroView } from './views/hero_view.js';
import { ReplayView } from './views/replay_view.js';
import { ArchitectureView } from './views/architecture_view.js';
import { EvaluationView } from './views/evaluation_view.js';
import { DispatchView } from './views/dispatch_view.js';
import { RoadmapView } from './views/roadmap_view.js';
import { ResearchView } from './views/research_view.js';
import { CodecView } from './views/codec_view.js';
import { DiagnosticsDrawer } from './views/diagnostics_view.js';
import { ProtocolStudioDrawer } from './views/protocol_wizard.js';
import { ShortcutsModal } from './views/shortcuts_modal.js';
import { StrategyBenchmarkDrawer } from './views/strategy_drawer.js';

const SCENE_NAMES = {
  hero: { code: 'SCENE 01', name: 'Hero Acoustic Stage' },
  replay: { code: 'SCENE 02', name: '3D Replay Lab' },
  architecture: { code: 'SCENE 03', name: 'PyTorch Transformer Cutaway' },
  evaluation: { code: 'SCENE 04', name: 'Evaluation & Pareto Arena' },
  dispatch: { code: 'SCENE 05', name: 'Push-to-Talk Dispatch Tunnel' },
  roadmap: { code: 'SCENE 06', name: '8-Week Build Helix' },
  research: { code: 'SCENE 07', name: '17-Node Research Constellation' },
  codec: { code: 'SCENE 08', name: 'Gilbert–Elliott Codec Chamber' },
};

class HalfSecondStudioApp {
  constructor() {
    this.canvas = document.getElementById('gl-canvas');
    this.preloader = document.getElementById('preloader');
    this.preloaderStatus = document.getElementById('preloader-status');
    this.activeView = 'hero';
    this.rafId = null;
    this.lastTime = performance.now();
    this.elapsedSec = 0;
  }

  async boot() {
    try {
      this._setPreloader('Compiling GLSL ES 3.00 shaders & HDR bloom FBOs…');
      this.core = new WebGLCore(this.canvas, { maxDpr: 2.0 });
      this.camera = new CameraRig(this.canvas);
      this.particles = new ParticleSystem(this.core, 1400, 900);

      // Instantiate all 7 interactive 3D scenes + shared FX rigs
      this.shockwaves = new ShockwaveManager(this.core, 8);
      this.sonarFloor = new SonarFloorPulse(this.core, -2.08);
      this.beaconRig = new AmbientBeaconRig(this.core);
      this.scenes = {
        hero: new HeroScene(this.core, this.particles),
        replay: new ReplayScene(this.core, this.particles),
        architecture: new TransformerScene(this.core, this.particles),
        evaluation: new EvalScene(this.core, this.particles),
        dispatch: new DispatchScene(this.core, this.particles),
        roadmap: new RoadmapScene(this.core, this.particles),
        codec: new CodecScene(this.core, this.particles),
      };
      this.camera.setPreset(this.scenes.hero.cameraPreset, true);

      // Floating 3D raycast hover tooltip pill
      this.hoverTooltip = document.createElement('div');
      this.hoverTooltip.className = 'canvas-tooltip';
      this.hoverTooltip.hidden = true;
      document.body.appendChild(this.hoverTooltip);
      let lastHoverCheck = 0;

      // Wire direct 3D object picking clicks + live hover highlights
      this.camera.onTap = (lx, ly) => {
        const scene = this._activeSceneObj();
        if (!scene?.pickables?.length) return;
        const meta = this.core.pickAt(lx, ly, this.camera.viewProjMat, scene.pickables);
        if (meta && scene.handlePick) {
          scene.handlePick(meta);
          if (meta.type === 'hero_word') {
            const tx = meta.field === 'boxes' ? -3.55 : 5.55;
            const col = meta.field === 'boxes' ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.08];
            this.shockwaves.trigger([tx, -0.4, 0.35], col, 5.2, 0.95);
          } else if (meta.type === 'replay_slot') {
            const sx = scene.slotX[meta.field * 3 + meta.slot];
            this.shockwaves.trigger([sx, -0.6, 0.4], [0.56, 0.96, 0.81], 4.2, 0.85);
          }
        }
      };

      this.canvas.addEventListener('pointermove', (e) => {
        if (this.camera.dragging) {
          this.hoverTooltip.hidden = true;
          this.canvas.style.cursor = 'grabbing';
          return;
        }
        const now = performance.now();
        if (now - lastHoverCheck < 55) return;
        lastHoverCheck = now;
        const scene = this._activeSceneObj();
        if (!scene?.pickables?.length) {
          this.hoverTooltip.hidden = true;
          this.canvas.style.cursor = 'grab';
          return;
        }
        const rect = this.canvas.getBoundingClientRect();
        const meta = this.core.pickAt(e.clientX - rect.left, e.clientY - rect.top, this.camera.viewProjMat, scene.pickables);
        if (scene.setHovered) scene.setHovered(meta);
        if (meta?.tooltip) {
          this.canvas.style.cursor = 'pointer';
          this.hoverTooltip.textContent = meta.tooltip;
          this.hoverTooltip.style.left = `${e.clientX}px`;
          this.hoverTooltip.style.top = `${e.clientY}px`;
          this.hoverTooltip.hidden = false;
        } else {
          this.canvas.style.cursor = 'grab';
          this.hoverTooltip.hidden = true;
        }
      });
      this.canvas.addEventListener('pointerleave', () => {
        this.hoverTooltip.hidden = true;
        const scene = this._activeSceneObj();
        if (scene?.setHovered) scene.setHovered(null);
      });

      this._setPreloader('Hydrating benchmark metrics & FastAPI / PyTorch link…');
      const health = await api.probeHealth();
      store.set({ backendLive: health.live, backendInfo: health.info });
      this._updateConnBadge(health);

      const [meta, seeds, knowledge, presetsRes] = await Promise.all([
        api.getMeta(),
        api.getSeeds(),
        api.getKnowledge(),
        api.getPresets(),
      ]);
      store.set({
        metrics: meta,
        seeds,
        knowledge,
        presets: presetsRes.presets || [],
      });

      this.scenes.evaluation.setData(meta, seeds, 'forced');
      this.scenes.roadmap.setData(knowledge?.references || [], new Set());

      // Update global telemetry figures
      document.getElementById('tele-calls').textContent = String(meta.total_calls || 600);
      document.getElementById('tele-seed').textContent = String(meta.seed ?? 42);

      // Mount diagnostic & consent drawers
      this.diagnostics = new DiagnosticsDrawer(async (callId) => {
        this.switchView('replay');
        await this.views.replay.ensureLoaded();
        const foundIdx = this.views.replay.pool.indexOf(callId);
        if (foundIdx >= 0) {
          await this.views.replay.loadCallAtPos(foundIdx);
        } else {
          this.views.replay.currentCall = await api.getCall(callId);
          this.views.replay.render();
          this.scenes.replay.setState(this.views.replay.currentCall, 0, null, false);
        }
      });
      this.protocolStudio = new ProtocolStudioDrawer();
      this.strategyBench = new StrategyBenchmarkDrawer();
      this.shortcuts = new ShortcutsModal();
      this.gpuOverlay = new GpuDiagnosticsOverlay(this.core, (mode) => {
        showToast(`Graphics preset set to ${mode.toUpperCase()}.`, 'info', 2000);
      });

      // Mount all 8 interactive view controllers
      const ctx = {
        switchView: (v) => this.switchView(v),
        camera: this.camera,
        heroScene: this.scenes.hero,
        replayScene: this.scenes.replay,
        txScene: this.scenes.architecture,
        evalScene: this.scenes.evaluation,
        dispatchScene: this.scenes.dispatch,
        roadmapScene: this.scenes.roadmap,
        codecScene: this.scenes.codec,
        shockwaves: this.shockwaves,
        openDiagnostics: () => this.diagnostics.open(),
        openProtocolStudio: () => this.protocolStudio.open(),
        openStrategyBench: () => this.strategyBench.open(),
        onMetricsUpdated: (nm) => {
          document.getElementById('tele-calls').textContent = String(nm.total_calls || 600);
          document.getElementById('tele-seed').textContent = String(nm.seed ?? 42);
          this.scenes.evaluation.setData(nm, store.get().seeds, store.get().evalMode);
          this.views.hero.render();
        },
      };

      this.views = {
        hero: new HeroView(document.getElementById('view-hero'), ctx),
        replay: new ReplayView(document.getElementById('view-replay'), ctx),
        architecture: new ArchitectureView(document.getElementById('view-architecture'), ctx),
        evaluation: new EvaluationView(document.getElementById('view-evaluation'), ctx),
        dispatch: new DispatchView(document.getElementById('view-dispatch'), ctx),
        roadmap: new RoadmapView(document.getElementById('view-roadmap'), ctx),
        research: new ResearchView(document.getElementById('view-research'), ctx),
        codec: new CodecView(document.getElementById('view-codec'), ctx),
      };

      // Sync 3D hero word click back to HUD toggle
      this.scenes.hero.onWordPick = (field) => this.views.hero.setField(field, true);
      this.scenes.replay.onSlotPick = (slot) => this.views.replay.pickSlot(slot, true);

      this._bindChrome();
      this._bindPaletteAndTour();
      this._bindResizeAndHotkeys();

      // Apply initial persisted preferences
      audioEngine.setEnabled(store.get().audioEnabled);
      this.core.bloomEnabled = store.get().bloomEnabled;
      this.camera.autoOrbit = store.get().autoOrbit;

      this.switchView(this._hashToView() || 'hero');
      this._startLoop();

      // Smooth fade-out preloader
      window.setTimeout(() => {
        this.preloader?.classList.add('hidden');
        if (health.live) {
          showToast(
            `Connected to FastAPI${health.info?.torch_available ? ` + PyTorch ${health.info.torch_version}` : ''}. All starter metrics are SIMULATED.`,
            'info',
            3800,
          );
        } else {
          showToast('Offline preview mode active (simulated snapshot). Run start.sh for live PyTorch + API.', 'warn', 4200);
        }
      }, 280);
    } catch (err) {
      this._setPreloader(`WebGL2 initialization error: ${err.message}`);
      console.error(err);
    }
  }

  _setPreloader(msg) {
    if (this.preloaderStatus) this.preloaderStatus.textContent = msg;
  }

  _hashToView() {
    const h = window.location.hash.replace('#', '').trim();
    return SCENE_NAMES[h] ? h : null;
  }

  _activeSceneObj() {
    if (this.activeView === 'research') return this.scenes.roadmap;
    return this.scenes[this.activeView] || this.scenes.hero;
  }

  _updateConnBadge(health) {
    const badge = document.getElementById('conn-badge');
    if (!badge) return;
    if (health.live) {
      badge.className = 'conn-badge mono live';
      badge.textContent = health.info?.torch_available ? 'LIVE · PYTORCH' : 'LIVE · FASTAPI';
    } else {
      badge.className = 'conn-badge mono offline';
      badge.textContent = 'OFFLINE SIM';
    }
  }

  switchView(viewId) {
    if (!SCENE_NAMES[viewId]) return;
    if (this.hoverTooltip) this.hoverTooltip.hidden = true;
    this.canvas.style.cursor = 'grab';
    this.activeView = viewId;
    window.history.replaceState(null, '', `#${viewId}`);
    store.set({ activeView: viewId });

    document.querySelectorAll('.nav-tab').forEach((t) => {
      t.classList.toggle('active', t.dataset.view === viewId);
    });
    document.querySelectorAll('.view-panel').forEach((p) => {
      p.classList.toggle('active', p.dataset.view === viewId);
    });

    const info = SCENE_NAMES[viewId];
    document.getElementById('tele-scene').textContent = info.code;
    document.getElementById('tele-scene-name').textContent = info.name;

    const scene = this._activeSceneObj();
    if (scene?.cameraPreset) {
      this.camera.setPreset(scene.cameraPreset);
    }

    // Lazy-hydrate view data when first visited
    const viewCtrl = this.views[viewId];
    if (viewCtrl && viewCtrl.ensureLoaded) viewCtrl.ensureLoaded();
  }

  _bindChrome() {
    document.getElementById('brand-btn')?.addEventListener('click', () => this.switchView('hero'));
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        audioEngine.playTone('switch');
        this.switchView(btn.dataset.view);
      });
    });

    const audioBtn = document.getElementById('btn-audio-toggle');
    audioBtn?.addEventListener('click', () => {
      const next = !store.get().audioEnabled;
      store.set({ audioEnabled: next });
      audioEngine.setEnabled(next);
      audioBtn.setAttribute('aria-pressed', String(next));
      audioBtn.classList.toggle('active', next);
      document.getElementById('audio-icon').textContent = next ? '♪' : '✕';
    });

    const orbitBtn = document.getElementById('btn-orbit-toggle');
    orbitBtn?.addEventListener('click', () => {
      const next = !store.get().autoOrbit;
      store.set({ autoOrbit: next });
      this.camera.autoOrbit = next;
      orbitBtn.setAttribute('aria-pressed', String(next));
      orbitBtn.classList.toggle('active', next);
    });

    const toggleZen = () => {
      const next = !store.get().zenMode;
      store.set({ zenMode: next });
      document.body.classList.toggle('zen-mode', next);
      document.getElementById('zen-restore-btn').hidden = !next;
      document.getElementById('btn-zen-toggle')?.setAttribute('aria-pressed', String(next));
    };
    document.getElementById('btn-zen-toggle')?.addEventListener('click', toggleZen);
    document.getElementById('zen-restore-btn')?.addEventListener('click', toggleZen);
    this._toggleZen = toggleZen;

    document.getElementById('btn-reset-cam')?.addEventListener('click', () => {
      const sc = this._activeSceneObj();
      if (sc?.cameraPreset) this.camera.setPreset(sc.cameraPreset);
    });

    const bloomBtn = document.getElementById('btn-bloom-toggle');
    bloomBtn?.addEventListener('click', () => {
      const next = !this.core.bloomEnabled;
      this.core.bloomEnabled = next;
      store.set({ bloomEnabled: next });
      bloomBtn.classList.toggle('active', next);
      bloomBtn.textContent = next ? 'Bloom ON' : 'Bloom OFF';
    });
  }

  _bindPaletteAndTour() {
    this.tour = new StoryTourController(
      (v) => this.switchView(v),
      this.scenes.hero,
      () => {
        const b = document.getElementById('btn-tour');
        if (b) b.textContent = 'Tour';
      },
    );
    document.getElementById('btn-tour')?.addEventListener('click', (e) => {
      this.tour.start();
      e.currentTarget.textContent = this.tour.running ? 'Stop Tour' : 'Tour';
    });

    const cmds = [
      { label: '01 · Overview & Hero Problem Stage', shortcut: '1', group: 'Scene', run: () => this.switchView('hero') },
      { label: '02 · Replay Lab 3D (Interactive Cases)', shortcut: '2', group: 'Scene', run: () => this.switchView('replay') },
      { label: '03 · PyTorch Temporal Transformer Cutaway', shortcut: '3', group: 'Scene', run: () => this.switchView('architecture') },
      { label: '04 · Evaluation Arena & Paired Bootstrap', shortcut: '4', group: 'Scene', run: () => this.switchView('evaluation') },
      { label: '05 · Push-to-Talk Dispatch Client Demo', shortcut: '5', group: 'Scene', run: () => this.switchView('dispatch') },
      { label: '06 · 8-Week Build Roadmap & Compute', shortcut: '6', group: 'Scene', run: () => this.switchView('roadmap') },
      { label: '07 · Research Sources, Hiring & Storyboard', shortcut: '7', group: 'Scene', run: () => this.switchView('research') },
      { label: '08 · Codec PLC, FSDD Rotation & Bilingual Lab', shortcut: '8', group: 'Scene', run: () => this.switchView('codec') },
      { label: 'Open Error Taxonomy & Disagreement Matrix', shortcut: 'D', group: 'ML Audit', run: () => this.diagnostics.open() },
      { label: 'Open 40-Speaker Consent & Script Studio', group: 'Protocol', run: () => this.protocolStudio.open() },
      { label: 'Compare vs Confirmation-Only & Opus FEC', group: 'Transport', run: () => this.strategyBench.open() },
      { label: 'Toggle GPU / WebGL2 Telemetry Monitor', shortcut: 'G', group: 'Perf', run: () => this.gpuOverlay.toggle() },
      { label: 'Download Standalone Audit Dossier (HTML)', group: 'Export', run: () => window.open('/api/export/audit.html', '_blank') },
      { label: 'Download All 1,200 Paired Cases (CSV)', group: 'Export', run: () => window.open('/api/export/cases.csv', '_blank') },
      { label: 'Keyboard Shortcuts & Controls Guide', shortcut: '?', group: 'Help', run: () => this.shortcuts.open() },
      { label: 'Inspect “Model broke a correct code” (−1 harm)', group: 'Replay', run: () => { store.set({ replayFilter: 'harm' }); this.switchView('replay'); } },
      { label: 'Inspect “Both codes can be fixed” (dual test)', group: 'Replay', run: () => { store.set({ replayFilter: 'dual' }); this.switchView('replay'); } },
      { label: 'Switch Hero Query → “How many boxes?”', group: 'Hero', run: () => { this.switchView('hero'); this.views.hero.setField('boxes'); } },
      { label: 'Switch Hero Query → “Which gate?”', group: 'Hero', run: () => { this.switchView('hero'); this.views.hero.setField('gate'); } },
      { label: 'Toggle Zen 3D Viewport Inspection', shortcut: 'F', group: 'View', run: () => this._toggleZen() },
      { label: 'Reset 3D Camera Shot', shortcut: 'R', group: 'Camera', run: () => this.camera.setPreset(this._activeSceneObj().cameraPreset) },
      { label: 'Start 45-Second Guided Tour', group: 'Tour', run: () => this.tour.start() },
    ];
    this.palette = new CommandPalette(cmds);
    document.getElementById('btn-cmdk')?.addEventListener('click', () => this.palette.open());
  }

  _bindResizeAndHotkeys() {
    window.addEventListener('resize', () => {
      this.core.resize(window.innerWidth, window.innerHeight);
    });

    const viewKeys = ['hero', 'replay', 'architecture', 'evaluation', 'dispatch', 'roadmap', 'research', 'codec'];
    window.addEventListener('keydown', (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      const typing = tag === 'input' || tag === 'textarea' || tag === 'select';

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        this.palette.toggle();
        return;
      }
      if (typing) return;
      if (e.key === '/') {
        e.preventDefault();
        this.palette.open();
      } else if (e.key >= '1' && e.key <= '8') {
        this.switchView(viewKeys[Number(e.key) - 1]);
      } else if (e.key.toLowerCase() === 'f') {
        this._toggleZen();
      } else if (e.key.toLowerCase() === 'r') {
        const sc = this._activeSceneObj();
        if (sc?.cameraPreset) this.camera.setPreset(sc.cameraPreset);
      } else if (e.key.toLowerCase() === 'm') {
        document.getElementById('btn-audio-toggle')?.click();
      } else if (e.key.toLowerCase() === 'g') {
        this.gpuOverlay.toggle();
      } else if (e.key.toLowerCase() === 'd') {
        this.diagnostics.open();
      } else if (e.key === '?') {
        this.shortcuts.toggle();
      } else if (e.key === 'ArrowRight' && this.activeView === 'replay') {
        this.views.replay.loadCallAtPos(this.views.replay.pos + 1);
      } else if (e.key === 'ArrowLeft' && this.activeView === 'replay') {
        this.views.replay.loadCallAtPos(this.views.replay.pos - 1);
      }
    });
  }

  _startLoop() {
    const fpsEl = document.getElementById('tele-fps');
    let lastFpsPush = 0;

    const frame = (now) => {
      this.rafId = window.requestAnimationFrame(frame);
      if (this.core.contextLost) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
      this.lastTime = now;
      this.elapsedSec += dt;

      const aspect = this.core.width / Math.max(this.core.height, 1);
      this.camera.update(dt, this.elapsedSec, aspect);
      this.particles.update(dt);

      // Feed live Web Audio spectrum & playhead progress into Hero 3D waveform & spectrogram
      const spec = audioEngine.sampleSpectrum();
      const prog = audioEngine.getPlaybackProgress();
      this.scenes.hero.setLiveSpectrum(spec.energy, spec.bins64, prog);

      const scene = this._activeSceneObj();
      if (scene.update) scene.update(dt, this.elapsedSec);
      this.shockwaves.update(dt);

      this.core.beginScenePass();
      scene.render(this.camera, this.elapsedSec);
      this.sonarFloor.renderRings(this.camera, this.elapsedSec, [0.06, 0.62, 0.58], 3);
      this.beaconRig.render(this.camera, this.elapsedSec);
      this.shockwaves.render(this.camera, this.elapsedSec);
      this.particles.render(this.camera.viewProjMat, this.elapsedSec, this.core.dpr);
      this.core.endScenePassWithBloom(this.elapsedSec, {
        threshold: 0.86,
        strength: 0.28,
        exposure: 1.03,
        vignette: 0.52,
      });

      if (fpsEl && now - lastFpsPush > 600) {
        fpsEl.textContent = String(this.core.fps);
        lastFpsPush = now;
      }
      this.gpuOverlay?.tick(now);
    };
    this.rafId = window.requestAnimationFrame(frame);
  }
}

const app = new HalfSecondStudioApp();
window.addEventListener('DOMContentLoaded', () => app.boot());
