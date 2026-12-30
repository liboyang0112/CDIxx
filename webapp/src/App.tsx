import { useState, type ReactNode } from 'react';
import { Toaster } from './components/ui';
import IndexPanel from './pages/index';
import PtychoPanel from './pages/ptycho';

const TABS = [
  { id: 'index', label: 'Monochromatization & CDI' },
  { id: 'ptycho', label: 'Ptychography' },
  { id: 'ssptycho', label: 'Single-Shot Ptychography' },
  { id: 'multi', label: 'Multi-Wavelength Ptychography' },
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
        <h1>Diffractive Imaging Interface</h1>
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
      {tab === 'ptycho' && <PtychoPanel />}
      {tab === 'ssptycho' && <Placeholder name="Single-Shot Ptychography" />}
      {tab === 'multi' && <Placeholder name="Multi-Wavelength Ptychography" />}
    </div>
  );
}