/**
 * Behaviour probes behind the experiments and the README numbers: runs every experiment
 * variant on onnxruntime-node (same q8 weights) and prints the probabilities.
 *   npx tsx scripts/probe.ts
 */
import { loadEngine } from '../tests/node-engine';
import { EXPERIMENTS } from '../src/lib/experiments.tsx';
import { draftToQuestion, withUid } from '../src/lib/presets';

const { run } = await loadEngine();
for (const exp of EXPERIMENTS) {
  console.log(`\n# ${exp.title}`);
  for (const v of exp.variants) {
    const { answers } = await run(v.state, [draftToQuestion(withUid(v.q))]);
    const a = answers[0];
    console.log(`  ${v.label.padEnd(18)} ${a.keys.map((k, i) => `${k}:${(a.probabilities[i] * 100).toFixed(1)}`).join('  ')}`);
  }
}
