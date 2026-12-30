// Shared UI primitives replacing layui (toasts, collapsible sections, autocomplete, config editor).
import { useEffect, useRef, useState, type ReactNode } from 'react';

// ---- Toast notifications (replaces layui.layer.msg) ----
export type ToastType = 'info' | 'success' | 'error';
interface Toast { id: number; msg: string; type: ToastType }
let toastId = 0;
const listeners = new Set<(t: Toast) => void>();

export function notify(msg: string, type: ToastType = 'info'): void {
  const t = { id: ++toastId, msg, type };
  listeners.forEach((fn) => fn(t));
}

export function Toaster(): ReactNode {
  const [toasts, setToasts] = useState<Toast[]>([]);
  useEffect(() => {
    const fn = (t: Toast) => {
      setToasts((prev) => [...prev, t]);
      setTimeout(() => setToasts((prev) => prev.filter((x) => x.id !== t.id)), 2600);
    };
    listeners.add(fn);
    return () => { listeners.delete(fn); };
  }, []);
  return (
    <div className="toaster">
      {toasts.map((t) => (
        <div key={t.id} className={`toast toast-${t.type}`}>{t.msg}</div>
      ))}
    </div>
  );
}

// ---- Collapsible section (replaces the fold/expand script) ----
export function Section({ title, children, defaultOpen = false }: {
  title: string; children: ReactNode; defaultOpen?: boolean;
}): ReactNode {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="card">
      <button type="button" className="section-title" onClick={() => setOpen((o) => !o)}>
        <span>{title}</span>
        <span className={`chevron ${open ? 'down' : 'right'}`}>{open ? '▾' : '▸'}</span>
      </button>
      {open && <div className="section-body">{children}</div>}
    </section>
  );
}

// ---- Autocomplete input (replaces the DOM-building autocomplete) ----
export function Autocomplete({ value, options, onChange, placeholder }: {
  value: string; options: string[]; onChange: (v: string) => void; placeholder?: string;
}): ReactNode {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onDoc = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener('mousedown', onDoc);
    return () => document.removeEventListener('mousedown', onDoc);
  }, []);
  const matches = value ? options.filter((o) => o.toLowerCase().startsWith(value.toLowerCase())) : [];
  return (
    <div className="ac" ref={ref}>
      <input
        value={value}
        placeholder={placeholder}
        onChange={(e) => { onChange(e.target.value); setOpen(true); }}
        onFocus={() => setOpen(true)}
      />
      {open && matches.length > 0 && (
        <div className="ac-list">
          {matches.map((m) => (
            <div key={m} className="ac-item" onMouseDown={() => { onChange(m); setOpen(false); }}>{m}</div>
          ))}
        </div>
      )}
    </div>
  );
}

// ---- Config textarea + save buttons ----
export function ConfigEditor({ value, onChange, rows = 10, onSave, onSaveDefault, busy }: {
  value: string; onChange: (v: string) => void; rows?: number;
  onSave?: () => void; onSaveDefault?: () => void; busy?: boolean;
}): ReactNode {
  return (
    <div className="config-editor">
      <textarea rows={rows} value={value} spellCheck={false} onChange={(e) => onChange(e.target.value)} />
      {(onSave || onSaveDefault) && (
        <div className="btn-row">
          {onSave && <button type="button" className="btn" disabled={busy} onClick={onSave}>Save</button>}
          {onSaveDefault && <button type="button" className="btn ghost" disabled={busy} onClick={onSaveDefault}>Save default</button>}
        </div>
      )}
    </div>
  );
}

// ---- Labeled field row ----
export function Field({ label, children }: { label: string; children: ReactNode }): ReactNode {
  return (
    <label className="field">
      <span className="field-label">{label}</span>
      {children}
    </label>
  );
}