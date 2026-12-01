/**
 * Runtime-agnostic Decision 2.0 engine: tokenizer + ONNX Runtime session + batching.
 *
 * The same code runs in the browser worker (onnxruntime-web) and in the Node tests
 * (onnxruntime-node), so the parity tests exercise exactly what ships.
 */
import { Tokenizer } from '@huggingface/tokenizers';
import { decodeAnswer, encode, questionToRow, type Answer, type Encoded, type Json, type Question, type ScoreBias } from './decision';

export const MODEL_REPO = 'onnx-community/Decision-2.0-Kai-0.6B-ONNX';
export const MODEL_FILES = {
  config: 'config.json',
  tokenizer: 'tokenizer.json',
  tokenizerConfig: 'tokenizer_config.json',
  graph: 'onnx/model_quantized.onnx',
  weights: 'onnx/model_quantized.onnx_data',
} as const;

/** Minimal surface of `onnxruntime-web` / `onnxruntime-node` that we use. */
export interface OrtModule {
  Tensor: new (type: 'int64', data: BigInt64Array, dims: number[]) => unknown;
}
export interface OrtSession {
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown }>>;
  inputNames: readonly string[];
}

export interface TokenizerApi {
  tokenize: (text: string) => number[];
  pieces: (ids: number[]) => string[];
}

export function makeTokenizer(tokenizerJson: object, tokenizerConfig: object): TokenizerApi {
  const tok = new Tokenizer(tokenizerJson as any, tokenizerConfig as any);
  return {
    // Each segment is tokenized on its own, without special tokens (as the reference encoder does).
    tokenize: (text) => tok.encode(text, { add_special_tokens: false }).ids,
    pieces: (ids) =>
      ids.map((id) => {
        const s = tok.decode([id], { skip_special_tokens: false });
        // Byte-level BPE: a multi-byte character (e.g. Korean) may be split across tokens.
        return s.includes('�') ? '·' : s;
      }),
  };
}

export interface BatchResult {
  encs: Encoded[];
  answers: Answer[];
  /** padded batch shape [B, L] */
  shape: [number, number];
  ms: number;
}

/**
 * One prompt per question, right-padded into a single batch and scored in ONE forward pass.
 * Graph: input_ids [B,L], attention_mask [B,L], answer_pos [B], option_pos [B,K] -> logits [B,K]
 */
export async function runBatch(
  ort: OrtModule,
  session: OrtSession,
  tokenize: (t: string) => number[],
  bias: ScoreBias,
  state: Json,
  questions: Question[],
  now: () => number = () => performance.now(),
): Promise<BatchResult> {
  const encs = questions.map((q) => encode(questionToRow(state, q), tokenize));
  const B = encs.length;
  const L = Math.max(...encs.map((e) => e.ids.length));
  const K = Math.max(...encs.map((e) => e.optionPos.length));
  const ids = new BigInt64Array(B * L);
  const mask = new BigInt64Array(B * L);
  const ans = new BigInt64Array(B);
  const opt = new BigInt64Array(B * K);
  encs.forEach((e, b) => {
    e.ids.forEach((v, i) => {
      ids[b * L + i] = BigInt(v);
      mask[b * L + i] = 1n;
    });
    ans[b] = BigInt(e.answerPos);
    e.optionPos.forEach((v, i) => (opt[b * K + i] = BigInt(v)));
  });
  const t0 = now();
  const out = await session.run({
    input_ids: new ort.Tensor('int64', ids, [B, L]),
    attention_mask: new ort.Tensor('int64', mask, [B, L]),
    answer_pos: new ort.Tensor('int64', ans, [B]),
    option_pos: new ort.Tensor('int64', opt, [B, K]),
  });
  const ms = now() - t0;
  const logits = Array.from(out.logits.data as Float32Array);
  const answers = encs.map((e, b) =>
    decodeAnswer(questions[b].type, e.keys, logits.slice(b * K, b * K + e.keys.length), bias),
  );
  return { encs, answers, shape: [B, L], ms };
}
