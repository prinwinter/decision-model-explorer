import { useSyncExternalStore } from 'react';
import type { Json, Question } from './decision';
import type { Device, RunItem, Stage, WorkerRequest, WorkerResponse } from './protocol';

export type Phase = 'probing' | 'idle' | 'loading' | 'ready' | 'error';

export interface ModelState {
  phase: Phase;
  webgpu: boolean;
  gpuInfo?: string;
  cached: boolean;
  isolated: boolean;
  /** bytes of the current stage ('download' or 'read') */
  loaded: number;
  total: number;
  stage?: Stage;
  device?: Device;
  threads?: number;
  loadMs?: number;
  error?: string;
  /** A load in this tab stopped at this stage without finishing, most likely because the page crashed and was reloaded. */
  interrupted?: Stage;
}

export interface RunResult {
  items: RunItem[];
  ms: number;
  batch: [number, number];
  device: Device;
  bias: Record<string, number[]>;
}

/**
 * While loading, the current stage is kept in sessionStorage. If a phone runs out of memory the
 * browser kills the page and reloads it; the stage is then still there, so the page knows the last
 * load did not finish. It then waits for a click instead of loading again by itself (which would
 * crash again, in a loop) and says what happened.
 */
const MARK = 'dme-loading';
const mark = (stage: Stage | null) => {
  try {
    if (stage) sessionStorage.setItem(MARK, stage);
    else sessionStorage.removeItem(MARK);
  } catch {}
};
const interrupted = (() => {
  try {
    return (sessionStorage.getItem(MARK) as Stage | null) ?? undefined;
  } catch {
    return undefined;
  }
})();
mark(null);

let state: ModelState = { phase: 'probing', webgpu: false, cached: false, isolated: false, loaded: 0, total: 0, interrupted };
const listeners = new Set<() => void>();
const set = (patch: Partial<ModelState>) => {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
};

let worker: Worker | null = null;
let reqSeq = 0;
let fellBack = false;
let autoLoaded = false;
/** `?model_host=https://mirror.example/models` loads the weights from a mirror instead of the HF Hub. */
const params = new URLSearchParams(location.search);
const modelHost = params.get('model_host') ?? undefined;
const debug = params.has('debug');
/** Hidden override for testing: `?device=webgpu` or `?device=wasm`. Default: WebGPU first, CPU (WASM) if unavailable or failing. */
const forcedDevice: Device = params.get('device') === 'webgpu' ? 'webgpu' : params.get('device') === 'wasm' ? 'wasm' : 'auto';
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void; timer: number }>();

/**
 * Watchdog: how long the worker may stay silent before it is considered stuck. Downloads post progress
 * all the time (and the worker aborts a stalled download itself after 30 s); creating the session and
 * the warm-up post nothing, and on a phone's CPU they can take a while.
 */
const SILENCE_MS: Record<Stage, number> = { download: 60_000, read: 60_000, session: 300_000, warmup: 300_000 };
const GPU_START_MS = 120_000; // WebGPU session + warm-up; past this, retry on the CPU
const RUN_MS = { webgpu: 120_000, wasm: 300_000 };
let watchdog = 0;
function armWatchdog() {
  clearTimeout(watchdog);
  if (state.phase !== 'loading') return;
  const stage = state.stage ?? 'download';
  const gpuStart = state.device === 'webgpu' && (state.stage === 'session' || state.stage === 'warmup');
  watchdog = window.setTimeout(() => {
    if (gpuStart && !fellBack) return fallBack('WebGPU did not finish starting in time');
    failLoad(`The model stopped responding while ${STAGE_TEXT[stage].toLowerCase()}. Reload the page and try again.`);
  }, gpuStart ? GPU_START_MS : SILENCE_MS[stage]);
}
export const STAGE_TEXT: Record<Stage, string> = {
  download: 'Downloading model weights',
  read: 'Loading from browser cache',
  session: 'Starting the model',
  warmup: 'Warming up the model',
};

function failLoad(error: string) {
  clearTimeout(watchdog);
  restartWorker();
  mark(null);
  set({ phase: 'error', error, stage: undefined });
}

/** WebGPU can fail (or hang) on some GPUs/drivers: retry once on the CPU (WASM) backend. */
function fallBack(reason: string) {
  fellBack = true;
  restartWorker();
  console.warn('[model] WebGPU failed, falling back to the CPU (WASM):', reason);
  set({ phase: 'loading', loaded: 0, total: 0, stage: undefined, device: 'wasm' });
  send({ type: 'load', device: 'wasm' });
  armWatchdog();
}

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL('../worker.ts', import.meta.url), { type: 'module' });
  worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
    const m = ev.data;
    switch (m.type) {
      case 'probe':
        // A probe can resolve late (StrictMode double-effects, slow requestAdapter()):
        // never let it override a later phase such as 'loading'.
        set({ ...(state.phase === 'probing' ? { phase: 'idle' as Phase } : {}), webgpu: m.webgpu, gpuInfo: m.gpuInfo, cached: state.cached || m.cached, isolated: m.isolated });
        // The weights are already in this browser: load them right away instead of waiting for a click,
        // unless the last load in this tab never finished (see MARK).
        if (m.cached && state.phase === 'idle' && !autoLoaded && !state.interrupted) {
          autoLoaded = true;
          modelClient.load();
        }
        break;
      case 'progress':
        set({ loaded: m.loaded, total: m.total });
        break;
      case 'stage':
        mark(m.stage);
        set({ stage: m.stage, device: m.device, loaded: 0, total: 0 });
        break;
      case 'notice':
        console.info('[model]', m.message);
        break;
      case 'ready':
        clearTimeout(watchdog);
        mark(null);
        set({ phase: 'ready', device: m.device, loadMs: m.loadMs, threads: m.threads, cached: true, stage: undefined, interrupted: undefined });
        break;
      case 'result': {
        const p = pending.get(m.reqId);
        if (p) {
          clearTimeout(p.timer);
          p.resolve({ items: m.items, ms: m.ms, batch: m.batch, device: m.device, bias: m.bias });
          pending.delete(m.reqId);
        }
        break;
      }
      case 'error':
        if (m.reqId !== undefined && pending.has(m.reqId)) {
          const p = pending.get(m.reqId)!;
          clearTimeout(p.timer);
          p.reject(new Error(m.message));
          pending.delete(m.reqId);
        } else if (m.during === 'load' && m.device === 'webgpu' && !fellBack) fallBack(m.message);
        else if (m.during === 'load' || state.phase === 'loading') failLoad(m.message);
        else {
          console.warn('[model]', m.message);
          if (state.phase === 'probing') set({ phase: 'idle' }); // still let the user try to load
        }
        break;
    }
    armWatchdog();
  };
  worker.onerror = (e) => {
    if (state.phase === 'loading' && state.device === 'webgpu' && !fellBack) fallBack(e.message || 'Worker error');
    else failLoad(e.message || 'The model worker crashed. Reload the page and try again.');
  };
  // Every new worker (also after a restart) first gets the mirror/debug settings and reports what it found.
  worker.postMessage({ type: 'probe', modelHost, debug } satisfies WorkerRequest);
  return worker;
}

const send = (msg: WorkerRequest) => getWorker().postMessage(msg);

function restartWorker() {
  worker?.terminate();
  worker = null;
  pending.forEach((p) => {
    clearTimeout(p.timer);
    p.reject(new Error('The model was restarted. Run it again.'));
  });
  pending.clear();
}

export const modelClient = {
  probe() {
    getWorker();
  },
  load() {
    if (state.phase === 'loading' || state.phase === 'ready') return;
    // after WebGPU failed or hung once, stay on the CPU
    const device: Device = forcedDevice === 'auto' && fellBack ? 'wasm' : forcedDevice;
    mark('download');
    set({ phase: 'loading', loaded: 0, total: 0, error: undefined, stage: undefined, device: undefined });
    send({ type: 'load', device });
    armWatchdog();
  },
  run(stateText: Json, questions: { id: string; question: Question }[]): Promise<RunResult> {
    const reqId = ++reqSeq;
    const limit = RUN_MS[state.device === 'webgpu' ? 'webgpu' : 'wasm'];
    return new Promise((resolve, reject) => {
      // A run that never answers (e.g. a lost GPU device) would leave "Running…" forever: give up,
      // restart the worker and offer to load the model again (on the CPU if it was the GPU).
      const timer = window.setTimeout(() => {
        pending.delete(reqId);
        if (state.device === 'webgpu') fellBack = true;
        restartWorker();
        set({ phase: 'error', error: `The model did not answer within ${limit / 1000} s. Load it again to continue.` });
        reject(new Error('The model stopped responding.'));
      }, limit);
      pending.set(reqId, { resolve, reject, timer });
      send({ type: 'run', reqId, state: stateText, questions });
    });
  },
};

export function useModel(): ModelState {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
  );
}
