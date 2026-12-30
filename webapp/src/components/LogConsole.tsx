import { useEffect, useRef, type ReactNode } from 'react';

// Console that sticks to the bottom as new log text arrives (unless the user scrolled up to read).
export function LogConsole({ text, className = 'log-console' }: { text: string; className?: string }): ReactNode {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    if (nearBottom) el.scrollTop = el.scrollHeight;
  }, [text]);
  return <div ref={ref} className={className}>{text || 'No log available'}</div>;
}