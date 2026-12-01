/**
 * Node helper: downloads the model files once into .cache/models/<repo>/ (a plain mirror
 * layout that the e2e test also serves to the browser) and builds the shared engine on
 * onnxruntime-node.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { MODEL_FILES, MODEL_REPO, makeTokenizer, runBatch } from '../src/lib/engine';
import type { Json, Question, ScoreBias } from '../src/lib/decision';

export const CACHE_DIR = new URL('../.cache/models/', import.meta.url).pathname;

export async function ensureFile(file: string): Promise<string> {
  const path = join(CACHE_DIR, MODEL_REPO, file);
  if (existsSync(path)) return path;
  mkdirSync(dirname(path), { recursive: true });
  const url = `https://huggingface.co/${MODEL_REPO}/resolve/main/${file}`;
  process.stderr.write(`downloading ${file} … `);
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  writeFileSync(path, Buffer.from(await res.arrayBuffer()));
  process.stderr.write('done\n');
  return path;
}

export async function loadTokenizer() {
  const tj = JSON.parse(readFileSync(await ensureFile(MODEL_FILES.tokenizer), 'utf8'));
  const tc = JSON.parse(readFileSync(await ensureFile(MODEL_FILES.tokenizerConfig), 'utf8'));
  return makeTokenizer(tj, tc);
}

export async function loadEngine() {
  const tok = await loadTokenizer();
  const config = JSON.parse(readFileSync(await ensureFile(MODEL_FILES.config), 'utf8'));
  const bias: ScoreBias = config.decision2.score_bias;
  await ensureFile(MODEL_FILES.weights);
  const session = await ort.InferenceSession.create(await ensureFile(MODEL_FILES.graph), { executionProviders: ['cpu'] });
  return {
    tok,
    bias,
    run: (state: Json, questions: Question[]) => runBatch(ort as any, session as any, tok.tokenize, bias, state, questions),
  };
}
