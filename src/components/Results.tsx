import type { Answer, Json } from '../lib/decision';

export const pct = (p: number, d = 1) => `${(p * 100).toFixed(d)}%`;
const descText = (d: Json) => (d === null ? '' : typeof d === 'string' ? d : JSON.stringify(d));

/** Probability bars for a Choice answer: key, optional description, bar, percentage. */
export function ProbBars({ answer, descriptions, mini = false }: { answer: Answer; descriptions?: Json[]; mini?: boolean }) {
  const { keys, probabilities: p } = answer;
  const max = Math.max(...p);
  return (
    <div className={mini ? 'mini-bars' : ''}>
      {keys.map((k, i) => {
        const sub = descText(descriptions?.[i] ?? null);
        return (
          <div key={k} className={`bar-row ${p[i] === max ? 'top' : ''}`} title={`${k}: ${pct(p[i], 2)}`}>
            <div className="k">{k}{!mini && sub && <small>{sub}</small>}</div>
            <div className="bar-track"><div className="bar-fill" style={{ width: `${p[i] * 100}%`, background: 'var(--accent)' }} /></div>
            <div className="v">{pct(p[i])}</div>
          </div>
        );
      })}
    </div>
  );
}
