/**
 * Decision 2.0 prompt encoding & answer decoding — a faithful TypeScript port of
 * `decision2/_vendor/dev2model/decision_model.py` (segments / encode) and
 * `infer.py` (question_to_row / normalized_answer / product_answer)
 * from https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B.
 *
 * This file has no browser or Node dependencies so it can be unit-tested in
 * Node against the reference fixtures produced by the official Python runtime.
 */

export type QuestionType = 'choice' | 'noul' | 'score';

export interface ChoiceQuestion {
  type: 'choice';
  instructions: string;
  /** option key -> description (empty string = no description, sent as null) */
  criteria: Record<string, string>;
}
export interface NoulQuestion {
  type: 'noul';
  instructions: string;
  /** optional custom descriptions; defaults to {false: "No", true: "Yes"} */
  criteria?: { false?: string; true?: string };
}
export interface ScoreQuestion {
  type: 'score';
  instructions: string;
  /** ordered level labels, lowest first (2..10 levels) */
  criteria: string[];
}
export type Question = ChoiceQuestion | NoulQuestion | ScoreQuestion;

/** JSON value accepted as state / description */
export type Json = string | number | boolean | null | Json[] | { [k: string]: Json };

export interface Option {
  key: string;
  description: Json;
}

export interface Row {
  state: Json;
  instructions: Json;
  options: Option[];
  task_type: QuestionType;
}

export const MAX_OPTIONS = 255;
export const MAX_SCORE_LEVELS = 10;
export const MAX_INPUT_TOKENS = 8192;

/**
 * Python `json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
 * JSON.stringify already emits compact output and leaves non-ASCII as-is; we only
 * need to sort object keys recursively.
 */
export function canonical(value: Json): string {
  const sortDeep = (v: Json): Json => {
    if (Array.isArray(v)) return v.map(sortDeep);
    if (v && typeof v === 'object') {
      const out: { [k: string]: Json } = {};
      for (const k of Object.keys(v).sort()) out[k] = sortDeep(v[k]);
      return out;
    }
    return v;
  };
  return JSON.stringify(sortDeep(value));
}

const payload = (v: Json): string => (typeof v === 'string' ? v : canonical(v));

/** `question_to_row`: turn a typed API question into the flat option list the model scores. */
export function questionToRow(state: Json, q: Question): Row {
  if (!q.instructions || !String(q.instructions).trim()) throw new Error('The question (instructions) is empty.');
  let options: Option[];
  if (q.type === 'score') {
    if (q.criteria.length < 2 || q.criteria.length > MAX_SCORE_LEVELS)
      throw new Error(`A Score question needs 2–${MAX_SCORE_LEVELS} levels.`);
    options = q.criteria.map((d, i) => ({ key: String(i), description: d }));
  } else if (q.type === 'noul') {
    const c = q.criteria ?? {};
    options = [
      { key: 'false', description: c.false?.trim() ? c.false : 'No' },
      { key: 'true', description: c.true?.trim() ? c.true : 'Yes' },
    ];
  } else {
    const entries = Object.entries(q.criteria);
    if (entries.length < 2 || entries.length > MAX_OPTIONS)
      throw new Error(`A Choice question needs 2–${MAX_OPTIONS} options.`);
    // The reference runtime sends empty descriptions as null.
    options = entries.map(([key, d]) => ({ key, description: d && d.trim() ? d : null }));
  }
  const keys = options.map((o) => o.key);
  if (keys.some((k) => !k)) throw new Error('An option key is empty.');
  if (new Set(keys).size !== keys.length) throw new Error('Option keys must be unique.');
  return { state, instructions: q.instructions, options, task_type: q.type };
}

export interface Segments {
  prefix: string;
  options: string[];
  suffix: string;
}

/** `segments`: the exact prompt text, split so each option can be tokenized separately. */
export function segments(row: Row): Segments {
  const prefix =
    `Context:\n${payload(row.state)}\n\n` +
    `Task type: ${row.task_type}\nQuestion:\n${payload(row.instructions)}\nOptions:`;
  const options = row.options.map(
    (o) => '\n<option>\n' + canonical({ key: o.key, description: o.description }) + '\n</option>',
  );
  const suffix = '\n\nSelect the single option best supported by the context and instructions.\nDecision:';
  return { prefix, options, suffix };
}

export type TokenizeFn = (text: string) => number[];

export interface Encoded {
  ids: number[];
  /** index of the last token of each option segment (the "option endpoint") */
  optionPos: number[];
  /** index of the final token ("Decision:"), the global query */
  answerPos: number;
  keys: string[];
  descriptions: Json[];
  /** token ranges for visualisation: [start, end) */
  spans: { kind: 'prefix' | 'option' | 'suffix'; start: number; end: number; optionIndex?: number }[];
  segments: Segments;
}

/** `encode`: tokenize segment-by-segment (no special tokens) and record endpoints. */
export function encode(row: Row, tokenize: TokenizeFn, maxLength = MAX_INPUT_TOKENS): Encoded {
  const seg = segments(row);
  const ids = tokenize(seg.prefix);
  const spans: Encoded['spans'] = [{ kind: 'prefix', start: 0, end: ids.length }];
  const optionPos: number[] = [];
  seg.options.forEach((text, i) => {
    const part = tokenize(text);
    if (!part.length) throw new Error('empty tokenized option');
    const start = ids.length;
    ids.push(...part);
    optionPos.push(ids.length - 1);
    spans.push({ kind: 'option', start, end: ids.length, optionIndex: i });
  });
  const tail = tokenize(seg.suffix);
  const start = ids.length;
  ids.push(...tail);
  spans.push({ kind: 'suffix', start, end: ids.length });
  if (ids.length > maxLength)
    throw new Error(`The input is ${ids.length} tokens, over the ${maxLength}-token limit (the model does not truncate).`);
  return {
    ids,
    optionPos,
    answerPos: ids.length - 1,
    keys: row.options.map((o) => o.key),
    descriptions: row.options.map((o) => o.description),
    spans,
    segments: seg,
  };
}

export function softmax(logits: number[], temperature = 1): number[] {
  const z = logits.map((v) => v / temperature);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Score-level offsets fitted by the authors (score_bias.json); added before softmax. */
export type ScoreBias = Record<string, number[]>;

export function applyScoreBias(kind: QuestionType, logits: number[], bias: ScoreBias): number[] {
  if (kind !== 'score') return logits;
  const row = bias[String(logits.length)];
  return row && row.length === logits.length ? logits.map((v, i) => v + row[i]) : logits;
}

export interface Answer {
  type: QuestionType;
  keys: string[];
  rawLogits: number[];
  /** logits after the score bias (identical to raw for choice/noul) */
  logits: number[];
  probabilities: number[];
  /** argmax key */
  top: string;
  /** noul: P(true) */
  noul?: number;
  /** score: expected level Σ i·p_i */
  score?: number;
  /** 1 − H(p)/log K, the runtime's normalized-entropy "confidence" */
  confidence: number;
}

/** `normalized_answer` + `product_answer` */
export function decodeAnswer(
  kind: QuestionType,
  keys: string[],
  rawLogits: number[],
  bias: ScoreBias,
  temperature = 1,
): Answer {
  const logits = applyScoreBias(kind, rawLogits, bias);
  const p = softmax(logits, temperature);
  let best = 0;
  p.forEach((v, i) => {
    if (v > p[best]) best = i;
  });
  const entropy = -p.reduce((a, v) => (v > 0 ? a + v * Math.log(v) : a), 0);
  const confidence = Math.max(0, Math.min(1, 1 - entropy / Math.log(keys.length)));
  const ans: Answer = { type: kind, keys, rawLogits, logits, probabilities: p, top: keys[best], confidence };
  if (kind === 'noul') ans.noul = p[keys.indexOf('true')];
  if (kind === 'score') ans.score = p.reduce((a, v, i) => a + Number(keys[i]) * v, 0);
  return ans;
}
