import { useLayoutEffect, useRef, type ReactNode } from 'react';

// Console that scrolls to the bottom as new log text arrives.
export function LogConsole({ text, className = 'log-console' }: { text: string; className?: string }): ReactNode {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [text]);
  return <div ref={ref} className={className}>{text || 'No log available'}</div>;
}