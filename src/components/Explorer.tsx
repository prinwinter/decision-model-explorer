import { useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { modelClient, useModel, type RunResult } from '../lib/model';
import type { Question } from '../lib/decision';
import { EXAMPLE, type Preset } from '../lib/presets';
import { IconAlert, IconPlay, IconPlus, IconReset } from './Icons';
import { ModelPanel } from './ModelPanel';
import { ProbBars } from './Results';

/* ───────────── draft store (kept in localStorage) ───────────── */
/** Context, question, and one text box per option, written "key: description". */
interface Draft {
  context: string;
  question: string;
  options: string[];
}
const fromPreset = (p: Pick<Preset, 'state' | 'questions'>): Draft => ({
  context: p.state,
  question: p.questions[0].instructions,
  options: p.questions[0].options.map((o) => (o.desc ? `${o.key}: ${o.desc}` : o.key)),
});
const KEY = 'dme-explorer-v6';

/** Read the fields into a Choice question, or say what to fix. Empty option boxes are ignored. */
function toQuestion(d: Draft): Question | { error: string } {
  if (!d.context.trim()) return { error: 'Enter the context.' };
  if (!d.question.trim()) return { error: 'Enter the question.' };
  const criteria: Record<string, string> = {};
  const rows = d.options.map((t) => t.trim()).filter(Boolean);
  for (const [n, t] of rows.entries()) {
    const i = t.indexOf(':');
    const key = (i < 0 ? t : t.slice(0, i)).trim();
    if (!key) return { error: `Option ${n + 1} needs a key before the colon.` };
    if (key in criteria) return { error: `The key "${key}" is used twice.` };
    criteria[key] = i < 0 ? '' : t.slice(i + 1).trim();
  }
  if (rows.length < 2) return { error: 'Give at least 2 options.' };
  return { type: 'choice', instructions: d.question.trim(), criteria };
}

/** A text field that grows with its content. Unless `multiline`, Enter does not add a line. */
function GrowingText({ value, onChange, multiline = false, ...rest }: { value: string; onChange: (v: string) => void; multiline?: boolean } & Omit<React.TextareaHTMLAttributes<HTMLTextAreaElement>, 'value' | 'onChange'>) {
  const ref = useRef<HTMLTextAreaElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = 'auto';
    // scrollHeight excludes the border; add it back so the content never overflows by a pixel or two
    el.style.height = `${el.scrollHeight + el.offsetHeight - el.clientHeight}px`;
    // Show a scrollbar only when a max-height really cuts the text off (not for sub-pixel rounding on high-DPI screens)
    el.style.overflowY = el.scrollHeight - el.clientHeight > 2 ? 'auto' : 'hidden';
  });
  return <textarea ref={ref} rows={1} value={value} onChange={(e) => onChange(multiline ? e.target.value : e.target.value.replace(/\s*\n\s*/g, ' '))}
    onKeyDown={(e) => !multiline && e.key === 'Enter' && !e.ctrlKey && !e.metaKey && e.preventDefault()} {...rest} />;
}

/**
 * One box per option. "Add option" appends an empty box and focuses it;
 * a box that is cleared disappears when you leave it.
 */
function OptionList({ options, onChange, readOnly = false }: { options: string[]; onChange: (o: string[]) => void; readOnly?: boolean }) {
  const list = useRef<HTMLDivElement>(null);
  const [focusLast, setFocusLast] = useState(false);
  useEffect(() => {
    if (!focusLast) return;
    const boxes = list.current?.querySelectorAll('textarea');
    boxes?.[boxes.length - 1]?.focus();
    setFocusLast(false);
  }, [focusLast]);
  const prune = (i: number, e: React.FocusEvent) => {
    if ((e.relatedTarget as HTMLElement | null)?.classList.contains('opt-add')) return; // about to add another one
    if (!options[i]?.trim() && options.length > 2) onChange(options.filter((_, j) => j !== i)); // keep at least two boxes
  };
  return (
    <div className="opt-list" role="group" aria-labelledby="in-options" ref={list}>
      {options.map((t, i) => (
        <GrowingText key={i} className="textarea opt-box" value={t} spellCheck={false} readOnly={readOnly}
          placeholder="key: description" aria-label={`Option ${i + 1}`}
          onChange={(v) => onChange(options.map((x, j) => (j === i ? v : x)))} onBlur={(e) => !readOnly && prune(i, e)} />
      ))}
      {!readOnly && (
        <button className="btn btn-sm opt-add" onClick={() => { onChange([...options.filter((t) => t.trim()), '']); setFocusLast(true); }}>
          <IconPlus size={14} /> Add option
        </button>
      )}
    </div>
  );
}

/** Example: the official model-card example, read-only. Custom: the user's own input, kept in localStorage. */
type Mode = 'example' | 'custom';
interface Store { mode: Mode; custom: Draft }
const EXAMPLE_DRAFT = fromPreset(EXAMPLE);
const BLANK: Draft = { context: '', question: '', options: ['', ''] };
const isDraft = (d: unknown): d is Draft => {
  const x = d as Draft;
  return !!x && typeof x.context === 'string' && typeof x.question === 'string' && Array.isArray(x.options) && x.options.every((o) => typeof o === 'string');
};
let store: Store = (() => {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Store | null;
    if (s && (s.mode === 'example' || s.mode === 'custom') && isDraft(s.custom)) return s;
  } catch {}
  return { mode: 'example', custom: BLANK };
})();
const subs = new Set<() => void>();
function setStore(s: Store) {
  store = s;
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch {}
  subs.forEach((f) => f());
}
const useStore = () => useSyncExternalStore((f) => (subs.add(f), () => subs.delete(f)), () => store);

/* ───────────── page: ① input → ② model → ③ probabilities, on one screen ───────────── */
export function Explorer() {
  const s = useStore();
  const example = s.mode === 'example';
  const d = example ? EXAMPLE_DRAFT : s.custom;
  const model = useModel();
  const [result, setLastRun] = useState<(RunResult & { input: string }) | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const q = useMemo(() => toQuestion(d), [d]);
  // The output is shown only while it matches the current input; any edit greys it out until the next run.
  const input = useMemo(() => JSON.stringify([d.context, q]), [d.context, q]);
  const err = 'error' in q ? q.error : null;
  const pristine = !d.context.trim() && !d.question.trim() && d.options.every((o) => !o.trim()); // an untouched Custom input: no warning yet
  const update = (patch: Partial<Draft>) => setStore({ ...s, custom: { ...s.custom, ...patch } });

  const run = async () => {
    if ('error' in q) return;
    setRunning(true);
    setError(null);
    try {
      const res = await modelClient.run(d.context, [{ id: 'q1', question: q }]);
      setLastRun({ ...res, input });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setRunning(false);
    }
  };

  // Ctrl/Cmd + Enter to run
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && model.phase === 'ready' && !err && !running) run();
    };
    window.addEventListener('keydown', h);
    return () => window.removeEventListener('keydown', h);
  });

  const item = result?.items[0];
  return (
    <div className="explorer">
      <div className="ex-flow">
        {/* ① input */}
        <section className="ex-col card ex-input" aria-labelledby="ex-c1">
          <div className="ex-col-head">
            <span className="num-badge">1</span><h2 id="ex-c1">Input</h2>
            {!example && (
              <button className="btn btn-ghost btn-sm" style={{ marginLeft: 'auto' }} disabled={pristine} title="Clear all fields"
                onClick={() => setStore({ ...s, custom: BLANK })}>
                <IconReset size={14} /> Reset
              </button>
            )}
            <div className="seg" role="radiogroup" aria-label="Input" style={{ marginLeft: example ? 'auto' : undefined }}>
              {(['example', 'custom'] as const).map((m) => (
                <button key={m} role="radio" aria-checked={s.mode === m} className={s.mode === m ? 'on' : ''} onClick={() => setStore({ ...s, mode: m })}>
                  {m === 'example' ? 'Example' : 'Custom'}
                </button>
              ))}
            </div>
          </div>
          <label className="label" htmlFor="in-context">Context</label>
          <GrowingText id="in-context" multiline className="textarea auto" value={d.context} onChange={(v) => update({ context: v })} spellCheck={false}
            readOnly={example} placeholder="The text to decide about" />
          <label className="label" htmlFor="in-question">Question</label>
          <GrowingText id="in-question" className="textarea auto" value={d.question} onChange={(v) => update({ question: v })} spellCheck={false}
            readOnly={example} placeholder="What should be decided?" />
          <span className="label" id="in-options">Options</span>
          <OptionList options={d.options} onChange={(options) => update({ options })} readOnly={example} />
          {err && !pristine && <div className="hint row gap-6" style={{ color: 'var(--warn)' }}><IconAlert size={14} /> {err}</div>}
        </section>

        <div className="ex-arrow" aria-hidden>→</div>

        {/* ② model */}
        <section className="ex-col card ex-model" aria-labelledby="ex-c2">
          <div className="ex-col-head"><span className="num-badge">2</span><h2 id="ex-c2">Decision model</h2></div>
          <ModelPanel bare />
          <button className="btn btn-primary btn-lg" onClick={run} disabled={model.phase !== 'ready' || !!err || running}>
            {running ? <><span className="spinner" /> Running…</> : <><IconPlay size={16} /> Run model</>}
          </button>
          {error && <div className="callout bad"><IconAlert /><span>{error}</span></div>}
        </section>

        <div className="ex-arrow" aria-hidden>→</div>

        {/* ③ probabilities */}
        <section className="ex-col card" aria-labelledby="ex-c3">
          <div className="ex-col-head"><span className="num-badge">3</span><h2 id="ex-c3">Output</h2></div>
          {item && result!.input === input && !running ? (
            <div className="ex-scroll">
              <div className="ex-res">
                <ProbBars answer={item.answer} descriptions={item.descriptions} mini />
              </div>
              <span className="hint ex-time">Decided in {result!.ms < 1000 ? `${Math.round(result!.ms)} ms` : `${(result!.ms / 1000).toFixed(1)} s`}</span>
            </div>
          ) : !('error' in q) && q.type === 'choice' ? (
            // Not run yet for this input: the same rows, greyed out and empty
            <div className="ex-scroll">
              <div className="ex-res pending" aria-label="Not run yet">
                <div className="mini-bars">
                  {Object.keys(q.criteria).map((k) => (
                    <div key={k} className="bar-row"><div className="k">{k}</div><div className="bar-track" /><div className="v">–</div></div>
                  ))}
                </div>
              </div>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
