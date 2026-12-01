import { useEffect, useState } from 'react';
import { modelClient } from './lib/model';
import { Explorer } from './components/Explorer';
import { IconGithub, IconMoon, IconSun } from './components/Icons';

// The repository whose README explains the model. The Pages workflow sets VITE_REPO_URL; this is the fallback.
const REPO_URL: string = import.meta.env.VITE_REPO_URL || 'https://github.com/prinwinter/decision-model-explorer';

function ThemeToggle() {
  const sysDark = () => matchMedia('(prefers-color-scheme: dark)').matches;
  const [theme, setTheme] = useState<string>(() => document.documentElement.dataset.theme || (sysDark() ? 'dark' : 'light'));
  const toggle = () => {
    const next = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('dme-theme', next); } catch {}
    setTheme(next);
  };
  return (
    <button className="btn btn-ghost icon-btn" onClick={toggle} aria-label="Toggle theme" title="Light / dark theme">
      {theme === 'dark' ? <IconSun /> : <IconMoon />}
    </button>
  );
}

export function App() {
  useEffect(() => modelClient.probe(), []);
  return (
    <>
      <header className="topbar">
        <div className="container wide topbar-inner">
          <a className="brand" href="#/">
            <span className="brand-mark">
              <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden><rect x="1" y="9" width="3" height="6" rx="1" fill="currentColor" opacity=".55" /><rect x="6.5" y="2" width="3" height="13" rx="1" fill="currentColor" /><rect x="12" y="6" width="3" height="9" rx="1" fill="currentColor" opacity=".75" /></svg>
            </span>
            Decision Model Explorer
          </a>
          <div className="topbar-right">
            <a className="btn btn-ghost btn-sm" href={`${REPO_URL}#how-does-the-model-decide`} target="_blank" rel="noreferrer">How it works ↗</a>
            <ThemeToggle />
            <a className="btn btn-ghost icon-btn" href={REPO_URL} target="_blank" rel="noreferrer" aria-label="GitHub repository" title="GitHub repository"><IconGithub /></a>
          </div>
        </div>
      </header>
      <main className="container wide main-explorer"><Explorer /></main>
    </>
  );
}
