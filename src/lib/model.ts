import { useSyncExternalStore } from 'react';
import type { Json, Question } from './decision';
import type { Device, RunItem, WorkerRequest, WorkerResponse } from './protocol';

export type Phase = 'probing' | 'idle' | 'loading' | 'ready' | 'error';

export interface ModelState {
  phase: Phase;
  webgpu: boolean;
  gpuInfo?: string;
  cached: boolean;
  isolated: boolean;
  loaded: number;
  total: number;
  currentFile?: string;
  device?: Device;
  threads?: number;
  loadMs?: number;
  error?: string;
}

export interface RunResult {
  items: RunItem[];
  ms: number;
  batch: [number, number];
  device: Device;
  bias: Record<string, number[]>;
}

let state: ModelState = { phase: 'probing', webgpu: false, cached: false, isolated: false, loaded: 0, total: 0 };
const listeners = new Set<() => void>();
const set = (patch: Partial<ModelState>) => {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
};

let worker: Worker | null = null;
let reqSeq = 0;
let probed = false;
let fellBack = false;
let autoLoaded = false;
/** `?model_host=https://mirror.example/models` loads the weights from a mirror instead of the HF Hub. */
const params = new URLSearchParams(location.search);
const modelHost = params.get('model_host') ?? undefined;
const debug = params.has('debug');
/** Hidden override for testing: `?device=webgpu` or `?device=wasm`. Default: WebGPU first, CPU (WASM) if unavailable or failing. */
const forcedDevice: Device = params.get('device') === 'webgpu' ? 'webgpu' : params.get('device') === 'wasm' ? 'wasm' : 'auto';
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>();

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
        // The weights are already in this browser: load them right away instead of waiting for a click.
        if (m.cached && state.phase === 'idle' && !autoLoaded) {
          autoLoaded = true;
          modelClient.load();
        }
        break;
      case 'progress':
        set({ loaded: m.loaded, total: m.total });
        break;
      case 'file':
        if (m.status === 'initiate') set({ currentFile: m.file });
        break;
      case 'notice':
        console.info('[model]', m.message);
        break;
      case 'ready':
        set({ phase: 'ready', device: m.device, loadMs: m.loadMs, threads: m.threads, cached: true });
        break;
      case 'result':
        pending.get(m.reqId)?.resolve({ items: m.items, ms: m.ms, batch: m.batch, device: m.device, bias: m.bias });
        pending.delete(m.reqId);
        break;
      case 'error':
        if (m.reqId !== undefined && pending.has(m.reqId)) {
          pending.get(m.reqId)!.reject(new Error(m.message));
          pending.delete(m.reqId);
        } else if (m.during === 'load' && m.device === 'webgpu' && !fellBack) {
          // WebGPU can fail on some GPUs/drivers: retry once on the CPU (WASM) backend.
          fellBack = true;
          restartWorker();
          console.warn('[model] WebGPU failed, falling back to the CPU (WASM):', m.message);
          set({ phase: 'loading', loaded: 0, total: 0 });
          send({ type: 'probe', modelHost, debug }); // re-applies mirror/debug settings in the new worker
          send({ type: 'load', device: 'wasm' });
        } else set({ phase: 'error', error: m.message });
        break;
    }
  };
  worker.onerror = (e) => set({ phase: 'error', error: e.message || 'Worker error' });
  return worker;
}

const send = (msg: WorkerRequest) => getWorker().postMessage(msg);

function restartWorker() {
  worker?.terminate();
  worker = null;
  pending.forEach((p) => p.reject(new Error('reset')));
  pending.clear();
}

export const modelClient = {
  probe() {
    if (probed) return;
    probed = true;
    send({ type: 'probe', modelHost, debug });
  },
  load() {
    if (state.phase === 'loading' || state.phase === 'ready') return;
    set({ phase: 'loading', loaded: 0, total: 0, error: undefined, currentFile: undefined });
    send({ type: 'load', device: forcedDevice });
  },
  run(stateText: Json, questions: { id: string; question: Question }[]): Promise<RunResult> {
    const reqId = ++reqSeq;
    return new Promise((resolve, reject) => {
      pending.set(reqId, { resolve, reject });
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
