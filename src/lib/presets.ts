import type { Question } from './decision';

/**
 * Editor-side representation of a question. The app asks Choice questions only:
 * Yes/No and Score are thin wrappers over a choice in the model (a Yes/No question
 * measured within ~1 point of the same question asked as a Choice with Yes/No options),
 * so the UI leaves them out. lib/decision.ts still supports all three types.
 */
export interface DraftQuestion {
  uid: string;
  instructions: string;
  /** key/description pairs */
  options: { key: string; desc: string }[];
}

export interface Preset {
  id: string;
  title: string;
  blurb: string;
  state: string;
  questions: Omit<DraftQuestion, 'uid'>[];
}

let uidSeq = 0;
export const uid = () => `q${Date.now().toString(36)}${(uidSeq++).toString(36)}`;
export const withUid = (q: Omit<DraftQuestion, 'uid'>): DraftQuestion => ({ ...q, uid: uid(), options: q.options.map((o) => ({ ...o })) });

export const choice = (instructions: string, opts: [string, string][]): Omit<DraftQuestion, 'uid'> => ({
  instructions, options: opts.map(([key, desc]) => ({ key, desc })),
});

/**
 * The first question of the only usage example in the official model card
 * (vllm-sr/Decision-2.0-Kai-0.6B, Quickstart), verbatim. The card also asks a Yes/No
 * ("Does the customer have a receipt?") and a Score question ("How urgent is this
 * request?" Routine / Soon / Today), which the app leaves out (Choice only).
 */
export const EXAMPLE: Preset = {
  id: 'model-card',
  title: 'Model card example',
  blurb: 'The Quickstart example from the official model card',
  state: 'The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.',
  questions: [
    choice('Which team should handle this request?', [
      ['returns', 'Refunds, replacements and damaged deliveries'],
      ['billing', 'Payments, invoices and charges'],
      ['technical', 'Product setup and faults'],
    ]),
  ],
};

/** Convert an editor draft into an API question. */
export function draftToQuestion(d: DraftQuestion): Question {
  return { type: 'choice', instructions: d.instructions, criteria: Object.fromEntries(d.options.map((o) => [o.key.trim(), o.desc])) };
}
