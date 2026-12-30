import { useState, type ReactNode } from 'react';
import { Toaster } from './components/ui';
import IndexPanel from './pages/index';

const TABS = [
  { id: 'index', label: 'Index' },
  { id: 'ptycho', label: 'Ptycho' },
  { id: 'ssptycho', label: 'SS-Ptycho' },
  { id: 'multi', label: 'Multi-ptycho' },
] as const;

type TabId = (typeof TABS)[number]['id'];

function Placeholder({ name }: { name: string }): ReactNode {
  return <div className="placeholder">The {name} panel is being ported from the legacy page.</div>;
}

export default function App(): ReactNode {
  const [tab, setTab] = useState<TabId>('index');
  return (
    <div className="app">
      <Toaster />
      <header className="app-header">
        <h1>ATTO CDI</h1>
        <span className="sub">Reactor-based coherent diffraction imaging portal</span>
      </header>
      <nav className="tab-bar">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            className={`tab ${tab === t.id ? 'active' : ''}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>
      {tab === 'index' && <IndexPanel />}
      {tab === 'ptycho' && <Placeholder name="Ptycho" />}
      {tab === 'ssptycho' && <Placeholder name="SS-Ptycho" />}
      {tab === 'multi' && <Placeholder name="Multi-ptycho" />}
    </div>
  );
}