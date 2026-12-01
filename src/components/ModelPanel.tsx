import { modelClient, useModel } from '../lib/model';
import { MODEL } from '../lib/protocol';
import { IconAlert, IconDownload } from './Icons';

const mb = (b: number) => (b / 1e6).toFixed(0);

/**
 * Model loader. The backend is chosen silently (WebGPU first, CPU/WASM if it is
 * missing or fails), so nothing about it is shown. `data-device` exposes the
 * backend actually used for tests.
 */
export function ModelPanel({ bare = false }: { bare?: boolean }) {
  const m = useModel();
  const pct = m.total ? Math.min(100, (m.loaded / m.total) * 100) : 0;

  return (
    <div className={`model-panel ${bare ? 'bare' : 'card'}`} data-device={m.phase === 'ready' ? m.device : undefined}>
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
          {m.phase === 'error' && (
            <div className="callout bad"><IconAlert /><div><b>Could not load the model.</b><div className="hint" style={{ color: 'inherit' }}>{m.error}</div></div></div>
          )}
        </div>
      )}

      {m.phase === 'loading' && (
        <div className="stack gap-8" style={{ marginTop: 14 }}>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="row gap-8" style={{ fontWeight: 600, fontSize: 14 }}><span className="spinner" style={{ color: 'var(--accent)' }} />
              {m.total && pct < 100 ? 'Downloading model weights' : 'Preparing the model'}
            </span>
            <span className="mono hint">{m.total ? `${mb(m.loaded)} / ${mb(m.total)} MB` : ''}</span>
          </div>
          <div className={`progress ${!m.total || pct >= 100 ? 'indeterminate' : ''}`}><div style={{ width: `${pct}%` }} /></div>
        </div>
      )}
    </div>
  );
}
