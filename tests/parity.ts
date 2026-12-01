/**
 * Parity test: this app's TypeScript encoder + engine vs. the official Python runtime
 * (fixtures from onnx-community/Decision-2.0-Kai-0.6B-ONNX/conversion/fixtures).
 *
 *   npm run test:tokens   # tokenization only (fast, ~12 MB download)
 *   npm run test:parity   # full model on onnxruntime-node (~620 MB download, cached)
 *
 * Checks (1) token ids / option endpoints are identical to the reference encoder and
 * (2) the q8 ONNX probabilities are within tolerance of the fp32 reference runtime.
 */
import { readFileSync } from 'node:fs';
import { encode, questionToRow, type Question } from '../src/lib/decision';
import { loadEngine, loadTokenizer } from './node-engine';

const fixtures = JSON.parse(readFileSync(new URL('./fixtures/reference-Kai-0.6B.json', import.meta.url), 'utf8'));
const tokensOnly = process.argv.includes('--tokens-only');
const engine = tokensOnly ? null : await loadEngine();
const tok = engine?.tok ?? (await loadTokenizer());

// The reference stored empty choice descriptions as null; our API takes ''.
const toQuestion = (q: any): Question =>
  q.type === 'choice' ? { ...q, criteria: Object.fromEntries(Object.entries(q.criteria).map(([k, v]) => [k, (v as string) ?? ''])) } : q;

let tokenMismatch = 0, worst = 0, flips = 0, n = 0;
for (const rec of fixtures) {
  const questions: Question[] = rec.cases.map((c: any) => toQuestion(rec.request.questions[c.question]));
  rec.cases.forEach((c: any, i: number) => {
    const e = encode(questionToRow(rec.request.state, questions[i]), tok.tokenize);
    if (JSON.stringify(e.ids) !== JSON.stringify(c.ids) || JSON.stringify(e.optionPos) !== JSON.stringify(c.option_pos) || e.answerPos !== c.answer_pos) {
      tokenMismatch++;
      console.log(`TOKEN MISMATCH ${rec.id}/${c.question}: ${e.ids.length} vs ${c.ids.length} tokens`);
    }
  });
  if (!engine) continue;
  const r = await engine.run(rec.request.state, questions); // one right-padded batch per record
  rec.cases.forEach((c: any, b: number) => {
    const a = r.answers[b];
    const ref: number[] = c.kind === 'noul' ? [1 - c.answer.noul, c.answer.noul] : a.keys.map((k) => c.answer.probabilities[k]);
    const d = Math.max(...a.probabilities.map((p, i) => Math.abs(p - ref[i])));
    if (a.keys[ref.indexOf(Math.max(...ref))] !== a.top) flips++;
    worst = Math.max(worst, d);
    n++;
    console.log(`${rec.id.padStart(10)} ${c.question.padEnd(12)} top=${a.top.padEnd(10)} maxΔ=${d.toFixed(4)}`);
  });
  console.log(`  (batch ${r.shape[0]}×${r.shape[1]} tokens in ${r.ms.toFixed(0)} ms)`);
}
console.log(`\ntoken mismatches: ${tokenMismatch}/${fixtures.reduce((a: number, r: any) => a + r.cases.length, 0)}`);
if (engine) console.log(`probabilities: worst Δ ${worst.toFixed(4)}, top-answer flips ${flips}/${n}`);
const ok = tokenMismatch === 0 && (!engine || (worst < 0.03 && flips === 0));
console.log(ok ? 'PARITY OK' : 'PARITY FAILED');
process.exit(ok ? 0 : 1);
