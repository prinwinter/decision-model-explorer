import { modelClient, STAGE_TEXT, useModel } from '../lib/model';
import { MODEL } from '../lib/protocol';
import { IconAlert, IconDownload } from './Icons';

const mb = (b: number) => (b / 1e6).toFixed(0);

/**
 * Model loader. The backend is chosen silently (WebGPU first, CPU/WASM if it is
 * missing or fails), so nothing about it is shown. `data-device` exposes the
 * backend actually used for tests. While loading, the current step is shown
 * (download → read from the browser cache → start → warm up).
 */
export function ModelPanel({ bare = false }: { bare?: boolean }) {
  const m = useModel();
  const bytes = (m.stage === 'download' || m.stage === 'read') && m.total > 0;
  const pct = bytes ? Math.min(100, (m.loaded / m.total) * 100) : 0;
  const slow = m.stage === 'session' || m.stage === 'warmup';

  return (
    <div className={`model-panel ${bare ? 'bare' : 'card'}`} data-device={m.phase === 'ready' ? m.device : undefined} data-stage={m.phase === 'loading' ? m.stage : undefined}>
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'baseline' }}>
        <span className="name">{MODEL.repo.split('/')[1]}</span>
        {/* The files the browser actually runs; that page links to the original model (vllm-sr) */}
        <a className="hint" href={`https://huggingface.co/${MODEL.repo}`} target="_blank" rel="noreferrer">Model card ↗</a>
      </div>

      {m.phase === 'probing' && <div className="row hint" style={{ marginTop: 12 }}><span className="spinner" /> Checking your browser…</div>}

      {(m.phase === 'idle' || m.phase === 'error') && (
        <div className="stack gap-12" style={{ marginTop: 14 }}>
          <button className="btn btn-primary btn-lg" onClick={() => modelClient.load()}>
            <IconDownload /> {m.cached ? 'Load model (from cache)' : `Download & run model (${MODEL.sizeMB} MB)`}
          </button>
          <div className="hint" style={{ textAlign: 'center', marginTop: -4 }}>Best on a computer with Chrome or Edge.</div>
          {m.phase === 'error' && (
            <div className="callout bad"><IconAlert /><div><b>Could not load the model.</b><div className="hint" style={{ color: 'inherit' }}>{m.error}</div></div></div>
          )}
          {m.phase === 'idle' && m.interrupted && (
            <div className="callout warn" role="status"><IconAlert /><div>
              <b>The last load did not finish.</b>
              <div className="hint" style={{ color: 'inherit' }}>
                {m.interrupted === 'download'
                  ? 'The page was reloaded during the download.'
                  : 'The page reloaded while the model was starting. This usually means the browser ran out of memory: close other tabs and apps, then try again.'}
              </div>
            </div></div>
          )}
        </div>
      )}

      {m.phase === 'loading' && (
        <div className="stack gap-8" style={{ marginTop: 14 }}>
          <div className="row" style={{ justifyContent: 'space-between', flexWrap: 'wrap', gap: '2px 12px' }}>
            <span className="row gap-8" style={{ fontWeight: 600, fontSize: 14 }}><span className="spinner" style={{ color: 'var(--accent)' }} />
              {m.stage ? STAGE_TEXT[m.stage] : 'Preparing'}
            </span>
            <span className="mono hint">{bytes ? `${mb(m.loaded)} / ${mb(m.total)} MB` : ''}</span>
          </div>
          <div className={`progress ${!bytes ? 'indeterminate' : ''}`}><div style={{ width: `${pct}%` }} /></div>
          {slow && <div className="hint">This can take a minute on a phone.</div>}
        </div>
      )}
    </div>
  );
}
