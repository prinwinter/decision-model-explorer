import type { ReactNode } from 'react';
import { choice, type DraftQuestion } from './presets';

/**
 * Experiments behind the README's "What the experiments show" table (not shown in the app). The numbers in each `insight` were
 * measured with the same q8 weights on onnxruntime-node (`npx tsx scripts/probe.ts`).
 */
export type Q = Omit<DraftQuestion, 'uid'>;
export interface Variant { label: string; state: string; q: Q; }
export interface Experiment {
  id: string;
  title: string;
  tag: 'Strength' | 'Caution' | 'Limit' | 'Design tip';
  question: string;
  variants: Variant[];
  /** what we measured with the reference pipeline (Node + ONNX Runtime, same q8 weights) */
  insight: ReactNode;
}

const ch = choice;
/** A yes/no question asked as a Choice (the app uses Choice questions only). */
const yn = (instructions: string): Q => choice(instructions, [['yes', 'Yes'], ['no', 'No']]);

const TEAMS: [string, string][] = [['returns', 'Refunds, replacements and damaged deliveries'], ['billing', 'Payments, invoices and charges'], ['technical', 'Product setup and faults']];
const ORDER = 'The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.';

export const EXPERIMENTS: Experiment[] = [
  {
    id: 'desc', title: 'Options are part of the input', tag: 'Design tip',
    question: 'The model reads each option as text. What changes when an option has only a key, versus a key plus a one-line description?',
    variants: [
      { label: 'A · keys only', state: ORDER, q: ch('Which team should handle this request?', TEAMS.map(([k]) => [k, ''])) },
      { label: 'B · keys + descriptions', state: ORDER, q: ch('Which team should handle this request?', TEAMS) },
    ],
    insight: <><b>returns</b>: about <b>41%</b> with keys only, <b>96%</b> with descriptions. The options are not fixed labels learned in training; their meaning comes from the text you give. <b>Always describe each option.</b></>,
  },
  {
    id: 'closed', title: 'It can only choose from your options', tag: 'Caution',
    question: 'The answer is always one of the given options. What happens when none of them is correct?',
    variants: [
      { label: 'A · no correct option', state: 'Paris is the capital and largest city of France.', q: ch('Which city is described as the capital?', [['berlin', 'Berlin'], ['madrid', 'Madrid'], ['rome', 'Rome']]) },
      { label: 'B · add "none"', state: 'Paris is the capital and largest city of France.', q: ch('Which city is described as the capital?', [['berlin', 'Berlin'], ['madrid', 'Madrid'], ['rome', 'Rome'], ['none', 'None of the listed cities']]) },
      { label: 'C · correct option included', state: 'Paris is the capital and largest city of France.', q: ch('Which city is described as the capital?', [['berlin', 'Berlin'], ['paris', 'Paris'], ['rome', 'Rome'], ['none', 'None of the listed cities']]) },
    ],
    insight: <>A spreads almost evenly (<b>30 / 36 / 34%</b>) but still "picks" madrid. A <b>none</b> option draws 54% in B, and paris gets <b>98.5%</b> in C. <b>Read the whole distribution, not just the top option</b>: a flat one means "none of these fit".</>,
  },
  {
    id: 'order', title: 'Options are compared together', tag: 'Strength',
    question: 'With causal attention an option cannot see the options after it. Does reordering them change the answer?',
    variants: [
      { label: 'A · original order', state: ORDER, q: ch('Which team should handle this request?', TEAMS) },
      { label: 'B · reversed', state: ORDER, q: ch('Which team should handle this request?', [...TEAMS].reverse()) },
      { label: 'C · moved to the middle', state: ORDER, q: ch('Which team should handle this request?', [TEAMS[1], TEAMS[0], TEAMS[2]]) },
    ],
    insight: <>All three give <b>returns ≈ 95–96%</b>. The final token sees every option and scores them against each other, so position barely matters. On ambiguous questions it can matter more.</>,
  },
  {
    id: 'reasoning', title: 'One pass, no reasoning', tag: 'Limit',
    question: 'Can it tell a true claim from a false one when the difference needs 3 + 4?',
    variants: [
      { label: 'A · true claim (7)', state: 'Alice has 3 apples and buys 4 more.', q: yn('Does Alice now have exactly 7 apples?') },
      { label: 'B · false claim (8)', state: 'Alice has 3 apples and buys 4 more.', q: yn('Does Alice now have exactly 8 apples?') },
    ],
    insight: <>yes gets <b>63% vs 60%</b>: barely different. It decides in one forward pass with no step-by-step reasoning, so arithmetic and multi-step logic are weak. <b>Use a generative LLM for reasoning and a decision model for fast choices.</b></>,
  },
];
