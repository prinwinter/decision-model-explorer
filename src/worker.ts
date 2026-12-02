/// <reference lib="webworker" />
/**
 * Inference worker. Loads Decision-2.0-Kai-0.6B (ONNX, q8) with ONNX Runtime Web and
 * answers typed questions. Everything runs locally in the browser; the only network
 * traffic is the one-time download of the model files from the Hugging Face Hub
 * (or a mirror), which is kept in Cache Storage for later visits.
 *
 * Two ORT builds are used on purpose:
 *  - `onnxruntime-web/webgpu` for the WebGPU execution provider;
 *  - `onnxruntime-web/wasm` (plain CPU build) for the fallback. The WebGPU bundle's CPU
 *    kernels lack `GatherBlockQuantized` (the model's 4-bit embedding op), so the plain
 *    build is required for CPU inference.
 */
import type { Json, Question, ScoreBias } from './lib/decision';
import { MODEL_FILES, MODEL_REPO, makeTokenizer, runBatch, type OrtModule, type OrtSession, type TokenizerApi } from './lib/engine';
import { MODEL, type Device, type RunItem, type WorkerRequest, type WorkerResponse } from './lib/protocol';

type RealDevice = Exclude<Device, 'auto'>;
const CACHE_NAME = 'dme-model-v1';
let host = 'https://huggingface.co/';
let fileUrl = (file: string) => `${host}${MODEL_REPO}/resolve/main/${file}`;

let ort: (OrtModule & { InferenceSession: any; env: any }) | null = null;
let session: OrtSession | null = null;
let tok: TokenizerApi | null = null;
let bias: ScoreBias = {};
let device: RealDevice | null = null;
let attempting: RealDevice | null = null;
let debug = false;

const post = (msg: WorkerResponse) => (self as unknown as Worker).postMessage(msg);
const log = (...a: unknown[]) => debug && console.log('[worker]', ...a);

/** Optional model mirror: serves the repo files as <host>/<repo>/<file> with CORS. */
function useMirror(h?: string) {
  if (!h) return;
  host = h.endsWith('/') ? h : `${h}/`;
  fileUrl = (file) => `${host}${MODEL_REPO}/${file}`;
}

async function hasWebGPU(): Promise<{ ok: boolean; info?: string }> {
  try {
    const gpu = (navigator as any).gpu;
    if (!gpu) return { ok: false };
    const adapter = await Promise.race([
      gpu.requestAdapter({ powerPreference: 'high-performance' }),
      new Promise((r) => setTimeout(() => r(null), 4000)),
    ]);
    if (!adapter) return { ok: false };
    const i = (adapter as any).info ?? {};
    const info = [i.vendor, i.architecture, i.description].filter(Boolean).join(' · ') || 'WebGPU';
    // A software adapter (SwiftShader, llvmpipe…) runs this model ~20× slower than the WASM CPU path
    // (measured: 66 s vs 3 s for one 3-question batch), so automatic selection treats it as "no WebGPU".
    const software = i.isFallbackAdapter === true || (adapter as any).isFallbackAdapter === true || /swiftshader|llvmpipe|lavapipe/i.test(info);
    return { ok: !software, info };
  } catch {
    return { ok: false };
  }
}

async function openCache(): Promise<Cache | null> {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null; // e.g. some private-browsing modes
  }
}

async function isCached(): Promise<boolean> {
  const c = await openCache();
  return !!(c && (await c.match(fileUrl(MODEL_FILES.weights)).catch(() => undefined)));
}

/** A download that receives no bytes for this long is aborted with an error (mobile networks drop silently). */
const STALL_MS = 30_000;
const stallError = (file: string) => new Error(`The download of ${file} stopped (no data for ${STALL_MS / 1000} s). Check your connection and try again.`);

/** fetch() that is aborted when no bytes arrive for STALL_MS. Call `alive()` on every chunk and `end()` when finished. */
async function fetchWatched(file: string) {
  const ctl = new AbortController();
  let timer = 0;
  let stalled = false;
  const alive = () => {
    clearTimeout(timer);
    timer = self.setTimeout(() => { stalled = true; ctl.abort(); }, STALL_MS);
  };
  const end = () => { clearTimeout(timer); ctl.abort(); }; // no-op for a body that was read to the end
  alive();
  try {
    const res = await fetch(fileUrl(file), { signal: ctl.signal });
    if (!res.ok) throw new Error(`Failed to download ${file} (HTTP ${res.status})`);
    return { res, alive, end, stalled: () => stalled };
  } catch (e) {
    end();
    throw stalled ? stallError(file) : e;
  }
}

/**
 * Reads a body into ONE buffer, preallocated from Content-Length when it is known: a 600 MB file
 * then costs 600 MB of memory, not twice that (a list of chunks plus the joined copy), which is what
 * pushes phones over their per-tab memory limit.
 */
async function readBody(res: Response, onBytes: (loaded: number) => void, alive?: () => void): Promise<Uint8Array> {
  const size = Number(res.headers.get('content-length')) || 0;
  if (!res.body) {
    const b = new Uint8Array(await res.arrayBuffer());
    onBytes(b.byteLength);
    return b;
  }
  let buf = new Uint8Array(size);
  let n = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    alive?.();
    if (n + value.byteLength > buf.byteLength) {
      // unknown or wrong length (e.g. a compressed small file): grow geometrically
      const bigger = new Uint8Array(Math.max(n + value.byteLength, buf.byteLength * 2, 1 << 16));
      bigger.set(buf.subarray(0, n));
      buf = bigger;
    }
    buf.set(value, n);
    n += value.byteLength;
    onBytes(n);
  }
  return n === buf.byteLength ? buf : buf.slice(0, n);
}

/** Room for the model in this origin's storage quota? Unknown → assume yes (a failed put falls back). */
async function cacheHasRoom(bytes: number): Promise<boolean> {
  try {
    const e = await navigator.storage?.estimate?.();
    return !e?.quota || e.quota - (e.usage ?? 0) > bytes * 1.1;
  } catch {
    return true;
  }
}

/** Aggregated byte progress over several files, posted at most every 100 ms. */
function progressOf(sizes: Record<string, number>) {
  const loaded: Record<string, number> = {};
  let last = 0;
  const post_ = (force = false) => {
    const now = performance.now();
    if (!force && now - last < 100) return;
    last = now;
    const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
    post({ type: 'progress', loaded: sum(loaded), total: Math.max(sum(sizes), sum(loaded)) });
  };
  return {
    size: (file: string, bytes: number) => { if (bytes) sizes[file] = bytes; },
    set: (file: string, bytes: number) => { loaded[file] = bytes; post_(); },
    flush: () => post_(true),
  };
}

/**
 * Gets every model file into memory with one copy each:
 *  1. download the files missing from Cache Storage, streaming them straight INTO the cache
 *     (nothing is held in this worker meanwhile); if there is no cache or no room, download into memory;
 *  2. read the files back from the cache.
 * Caching finishes before the ONNX session is created, so the two never hold copies at the same time.
 */
async function loadFiles(device: RealDevice): Promise<Record<string, Uint8Array>> {
  const files = Object.values(MODEL_FILES) as string[];
  let cache = await openCache();
  const missing: string[] = [];
  for (const f of files) if (!cache || !(await cache.match(fileUrl(f)).catch(() => undefined))) missing.push(f);
  const inMemory: Record<string, Uint8Array> = {};

  if (missing.length) {
    post({ type: 'stage', stage: 'download', device });
    const p = progressOf({ [MODEL_FILES.weights]: MODEL.sizeMB * 1e6 }); // a size estimate until the headers arrive
    if (cache && !(await cacheHasRoom(MODEL.sizeMB * 1e6))) {
      console.warn('[cache] not enough storage quota: the model will be downloaded again on the next visit.');
      cache = null;
    }
    const download = async (f: string): Promise<void> => {
      const w = await fetchWatched(f);
      const len = w.res.headers.get('content-length');
      p.size(f, Number(len) || 0);
      let refetch = false;
      try {
        if (cache && w.res.body) {
          let n = 0;
          const counted = w.res.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
            transform(chunk, c) { w.alive(); n += chunk.byteLength; p.set(f, n); c.enqueue(chunk); },
          }));
          const headers: Record<string, string> = { 'content-type': 'application/octet-stream' };
          if (len) headers['content-length'] = len;
          try {
            await cache.put(fileUrl(f), new Response(counted, { headers }));
          } catch (e) {
            if (w.stalled()) throw e;
            // Storage full, or a browser that refuses large entries (private windows): caching must
            // never block loading. The body was used up, so download it again, into memory this time.
            console.warn(`[cache] ${f} could not be cached; downloading it into memory instead.`, e);
            cache = null;
            refetch = true;
          }
        } else {
          inMemory[f] = await readBody(w.res, (n) => p.set(f, n), w.alive);
        }
      } catch (e) {
        throw w.stalled() ? stallError(f) : e;
      } finally {
        w.end();
      }
      if (refetch) {
        p.set(f, 0);
        await download(f);
      }
    };
    await Promise.all(missing.map(download));
    p.flush();
  }

  const fromCache = files.filter((f) => !inMemory[f]);
  if (fromCache.length) {
    post({ type: 'stage', stage: 'read', device });
    const c = cache ?? (await openCache());
    const p = progressOf({});
    await Promise.all(fromCache.map(async (f) => {
      const res = await c?.match(fileUrl(f));
      if (!res) throw new Error(`${f} is missing from the browser cache. Reload the page and try again.`);
      p.size(f, Number(res.headers.get('content-length')) || 0);
      inMemory[f] = await readBody(res, (n) => p.set(f, n));
    }));
    p.flush();
  }
  return inMemory;
}

async function loadAll(want: RealDevice) {
  const files = await loadFiles(want);
  const dec = new TextDecoder();
  bias = JSON.parse(dec.decode(files[MODEL_FILES.config])).decision2?.score_bias ?? {};
  tok = makeTokenizer(JSON.parse(dec.decode(files[MODEL_FILES.tokenizer])), JSON.parse(dec.decode(files[MODEL_FILES.tokenizerConfig])));
  // the only copy of the weights; ONNX Runtime copies them into its own memory (WASM heap or GPU) and
  // this one is freed when loadAll() returns
  const graph = files[MODEL_FILES.graph];
  const weights = files[MODEL_FILES.weights];

  log('files ready; creating session on', want);
  post({ type: 'stage', stage: 'session', device: want });
  ort = (want === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm')) as any;
  ort!.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
  if (debug) ort!.env.logLevel = 'verbose';
  session = await ort!.InferenceSession.create(graph, {
    executionProviders: [want],
    graphOptimizationLevel: 'all',
    externalData: [{ path: 'model_quantized.onnx_data', data: weights }],
  });
  device = want;
  log('session ready', session!.inputNames);
}

const forward = (state: Json, questions: Question[]) => runBatch(ort!, session!, tok!.tokenize, bias, state, questions);

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'probe') {
      useMirror(msg.modelHost);
      debug = !!msg.debug;
      const [gpu, cached] = await Promise.all([hasWebGPU(), isCached()]);
      post({ type: 'probe', webgpu: gpu.ok, gpuInfo: gpu.info, cached, isolated: self.crossOriginIsolated });
      return;
    }

    if (msg.type === 'load') {
      const t0 = performance.now();
      const want: RealDevice = msg.device === 'auto' ? ((await hasWebGPU()).ok ? 'webgpu' : 'wasm') : msg.device;
      attempting = want;
      await loadAll(want);
      // warm-up + sanity check (also surfaces unsupported GPU kernels early)
      post({ type: 'stage', stage: 'warmup', device: want });
      const w = await forward('ok', [{ type: 'noul', instructions: 'Is this a test?' }]);
      if (!w.answers[0].probabilities.every(Number.isFinite)) throw new Error('Warm-up produced invalid results (NaN).');
      post({ type: 'ready', device: want, loadMs: performance.now() - t0, threads: ort!.env.wasm.numThreads ?? 1 });
      return;
    }

    if (msg.type === 'run') {
      if (!session) throw new Error('The model is not loaded yet.');
      const r = await forward(msg.state, msg.questions.map((q) => q.question));
      const items: RunItem[] = r.encs.map((e, b) => ({
        id: msg.questions[b].id,
        answer: r.answers[b],
        descriptions: e.descriptions,
        ids: e.ids,
        tokens: tok!.pieces(e.ids),
        spans: e.spans,
        optionPos: e.optionPos,
        answerPos: e.answerPos,
        prompt: e.segments.prefix + e.segments.options.join('') + e.segments.suffix,
      }));
      post({ type: 'result', reqId: msg.reqId, items, ms: r.ms, batch: r.shape, device: device!, bias });
      return;
    }
  } catch (err) {
    log('error', err);
    post({ type: 'error', reqId: (msg as any).reqId, message: String((err as Error)?.message ?? err), during: msg.type, device: device ?? attempting ?? undefined });
  }
};
