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
import type { Device, RunItem, WorkerRequest, WorkerResponse } from './lib/protocol';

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

/** Download (or read from Cache Storage) with byte-level progress. Cache failures never block loading. */
async function fetchFile(file: string, onBytes: (delta: number, total?: number) => void): Promise<Uint8Array> {
  const url = fileUrl(file);
  const cache = await openCache();
  const hit = cache ? await cache.match(url).catch(() => undefined) : undefined;
  const res = hit ?? (await fetch(url));
  if (!res.ok) throw new Error(`Failed to download ${file} (HTTP ${res.status})`);
  const total = Number(res.headers.get('content-length')) || undefined;
  onBytes(0, total);
  let buf: Uint8Array;
  if (res.body) {
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      n += value.byteLength;
      onBytes(value.byteLength);
    }
    buf = new Uint8Array(n);
    let o = 0;
    for (const c of chunks) {
      buf.set(c, o);
      o += c.byteLength;
    }
  } else {
    buf = new Uint8Array(await res.arrayBuffer());
    onBytes(buf.byteLength);
  }
  if (!hit && cache) {
    cache
      .put(url, new Response(buf as BlobPart, { headers: { 'content-type': 'application/octet-stream', 'content-length': String(buf.byteLength) } }))
      .catch((e) => console.warn(`[cache] ${file}: could not be cached; it will be downloaded again on the next visit.`, e));
  }
  return buf;
}

async function loadAll(want: RealDevice) {
  // aggregate progress over all files (sizes become known as each response arrives)
  const totals: Record<string, number> = {};
  const loaded: Record<string, number> = {};
  const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);
  const get = (file: string) =>
    fetchFile(file, (d, t) => {
      if (t) totals[file] = t;
      loaded[file] = (loaded[file] ?? 0) + d;
      post({ type: 'progress', loaded: sum(loaded), total: sum(totals) });
    });
  post({ type: 'file', file: MODEL_FILES.weights, status: 'initiate' });
  const dec = new TextDecoder();
  const [config, tj, tc, graph, weights] = await Promise.all([
    get(MODEL_FILES.config), get(MODEL_FILES.tokenizer), get(MODEL_FILES.tokenizerConfig), get(MODEL_FILES.graph), get(MODEL_FILES.weights),
  ]);
  bias = JSON.parse(dec.decode(config)).decision2?.score_bias ?? {};
  tok = makeTokenizer(JSON.parse(dec.decode(tj)), JSON.parse(dec.decode(tc)));

  log('files ready; creating session on', want);
  post({ type: 'file', file: 'session', status: 'initiate' });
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
