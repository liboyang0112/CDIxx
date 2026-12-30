// Full-screen image inspector: drag to pan, fit-to-screen on load, Esc/close to exit.
import { useEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react';

export function InspectOverlay({ src, onClose }: { src: string; onClose: () => void }): ReactNode {
  const imgRef = useRef<HTMLImageElement>(null);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [scale, setScale] = useState(1);
  const drag = useRef<{ startX: number; startY: number; ox: number; oy: number } | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);

  const onLoad = () => {
    const img = imgRef.current;
    if (!img || !img.naturalWidth) return;
    const s = Math.max(window.innerWidth / img.naturalWidth, window.innerHeight / img.naturalHeight, 1);
    setScale(s);
    setOffset({
      x: (window.innerWidth - img.naturalWidth * s) / 2,
      y: (window.innerHeight - img.naturalHeight * s) / 2,
    });
  };

  const onDown = (e: MouseEvent) => { drag.current = { startX: e.clientX, startY: e.clientY, ox: offset.x, oy: offset.y }; };
  const onMove = (e: MouseEvent) => {
    if (!drag.current) return;
    setOffset({ x: drag.current.ox + (e.clientX - drag.current.startX), y: drag.current.oy + (e.clientY - drag.current.startY) });
  };
  const onUp = () => { drag.current = null; };

  return (
    <div className="inspect-overlay" onMouseDown={onDown} onMouseMove={onMove} onMouseUp={onUp} onMouseLeave={onUp}>
      <button type="button" className="inspect-close" onClick={onClose}>Close (Esc)</button>
      <img
        ref={imgRef}
        src={src}
        onLoad={onLoad}
        style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
      />
    </div>
  );
}