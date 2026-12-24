/**
 * HalfSecond Studio — Unidirectional Reactive State Store + Toast System
 * Persists user preferences (completed roadmap tasks, protocol checklist, mute, bloom) to localStorage.
 */

const STORAGE_KEY = 'halfsecond_studio_state_v1';

function loadPersisted() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}

function savePersisted(slice) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(slice));
  } catch {
    // Ignore storage quota errors in restricted browsing modes
  }
}

class StudioStore {
  constructor() {
    const saved = loadPersisted();
    this.state = {
      activeView: 'hero',
      backendLive: false,
      backendInfo: null,
      evidenceLevel: 'SIMULATED',
      metrics: null,
      seeds: null,
      knowledge: null,
      presets: [],
      audioEnabled: saved.audioEnabled ?? true,
      bloomEnabled: saved.bloomEnabled ?? true,
      autoOrbit: saved.autoOrbit ?? true,
      zenMode: false,
      completedTasks: saved.completedTasks || ['w1-t1'],
      checkedProtocol: saved.checkedProtocol || ['pc-1', 'pc-4'],
      heroQuery: 'boxes',
      replayFilter: 'all',
      replayCallIdx: 0,
      replayField: 0,
      replaySelectedSlot: null,
      evalMode: 'forced',
      lastBootstrap: null,
      lastInspection: null,
    };
    this.listeners = new Set();
  }

  get() {
    return this.state;
  }

  subscribe(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  set(patch) {
    const prev = this.state;
    this.state = { ...prev, ...patch };
    if (
      'audioEnabled' in patch ||
      'bloomEnabled' in patch ||
      'autoOrbit' in patch ||
      'completedTasks' in patch ||
      'checkedProtocol' in patch
    ) {
      savePersisted({
        audioEnabled: this.state.audioEnabled,
        bloomEnabled: this.state.bloomEnabled,
        autoOrbit: this.state.autoOrbit,
        completedTasks: this.state.completedTasks,
        checkedProtocol: this.state.checkedProtocol,
      });
    }
    for (const fn of this.listeners) {
      fn(this.state, prev, patch);
    }
  }

  toggleTask(taskId) {
    const set = new Set(this.state.completedTasks);
    if (set.has(taskId)) set.delete(taskId);
    else set.add(taskId);
    this.set({ completedTasks: Array.from(set) });
  }

  toggleProtocolItem(id) {
    const set = new Set(this.state.checkedProtocol);
    if (set.has(id)) set.delete(id);
    else set.add(id);
    this.set({ checkedProtocol: Array.from(set) });
  }
}

export const store = new StudioStore();

/** Floating toast notification helper. */
export function showToast(message, kind = 'info', durationMs = 3400) {
  const stack = document.getElementById('toast-stack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = message;
  stack.appendChild(el);
  window.setTimeout(() => {
    el.style.opacity = '0';
    el.style.transform = 'translateX(14px)';
    el.style.transition = 'opacity 220ms ease, transform 220ms ease';
    window.setTimeout(() => el.remove(), 240);
  }, durationMs);
}
