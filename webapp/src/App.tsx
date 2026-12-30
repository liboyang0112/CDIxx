import { useState, type ReactNode } from 'react';
import { Toaster } from './components/ui';
import IndexPanel from './pages/index';
import PtychoPanel from './pages/ptycho';
import SsptychoPanel from './pages/ssptycho';
import MultiPtychoPanel from './pages/multi_ptycho';

const TABS = [
  { id: 'index', label: 'Monochromatization & CDI' },
  { id: 'ptycho', label: 'Ptychography' },
  { id: 'ssptycho', label: 'Single-Shot Ptychography' },
  { id: 'multi', label: 'Multi-Wavelength Ptychography' },
] as const;

type TabId = (typeof TABS)[number]['id'];

export default function App(): ReactNode {
  const [tab, setTab] = useState<TabId>('index');
  return (
    <div className="app">
      <Toaster />
      <header className="app-header">
        <h1>Diffractive Imaging Interface</h1>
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
      {tab === 'ssptycho' && <SsptychoPanel />}
      {tab === 'multi' && <MultiPtychoPanel />}
    </div>
  );
}