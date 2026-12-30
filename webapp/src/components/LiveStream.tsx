// Live fMP4 stream over Media Source Extensions, with a saved-result-video fallback.
// Mirrors connectFMP4Stream from main.js: while a job runs we stream live.php?sock=... via MSE;
// when idle we play the saved recon_*.mp4 instead. Segments are QUEUED and drained on updateend
// (never dropped while the SourceBuffer is busy), and playback is pulled back to buffered.start(0)
// — never forward-jumped to the live edge (that skip was the old main.js bug).
import { useEffect, useRef, type ReactNode } from 'react';

const CODECS = [
  'video/mp4;codecs="hvc1.1.6.L93.90"',
  'video/mp4;codecs="hev1.1.6.L93.90"',
  'video/mp4;codecs="avc1.640028"',
  'video/mp4;codecs="avc1.42001f"',
];

export function LiveStream({ sockPath, active, fallbackSrc }: {
  sockPath: string;
  active: boolean;
  fallbackSrc?: string;
}): ReactNode {
  const videoRef = useRef<HTMLVideoElement>(null);

  // Idle: play the saved result video (mirrors showFallbackVideoMJPEG).
  useEffect(() => {
    const video = videoRef.current;
    if (!video || active || !fallbackSrc) return;
    if (video.getAttribute('src') !== fallbackSrc) {
      video.src = fallbackSrc;
      video.play().catch(() => {});
    }
  }, [active, fallbackSrc]);

  // Running: stream live fMP4 through MSE with a pending queue.
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;

    let stopped = false;
    let ready = false;
    let mediaSource: MediaSource | null = null;
    let sourceBuffer: SourceBuffer | null = null;
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    let connectTimer: number | null = null;
    let objectUrl: string | null = null;
    const pending: ArrayBuffer[] = [];

    const url = 'live.php?sock=' + encodeURIComponent(sockPath);

    // Drain the queue one fragment at a time, chaining on updateend.
    function pump() {
      if (stopped || !sourceBuffer || !ready) return;
      if (sourceBuffer.updating || pending.length === 0) return;
      const data = pending.shift()!;
      sourceBuffer.addEventListener('updateend', () => {
        if (stopped || !video) return;
        try {
          const b = sourceBuffer!.buffered;
          // Pull playback back to the buffer start if it fell behind; never jump forward.
          if (b.length > 0 && video.currentTime < b.start(0)) video.currentTime = b.start(0);
          if (video.paused) video.play().catch(() => {});
        } catch { /* ignore */ }
        pump();
      }, { once: true });
      try { sourceBuffer.appendBuffer(data); } catch { /* drop on quota error */ }
    }

    function appendSegment(data: ArrayBuffer) {
      if (stopped) return;
      pending.push(data);   // queue — never dropped while the buffer is busy
      pump();
    }

    function setupMediaSource() {
      if (mediaSource && mediaSource.readyState !== 'closed') mediaSource.close();
      ready = false;
      sourceBuffer = null;
      const ms = new MediaSource();
      mediaSource = ms;
      objectUrl = URL.createObjectURL(ms);
      video.src = objectUrl;
      ms.addEventListener('sourceopen', () => {
        const mime = CODECS.find((t) => MediaSource.isTypeSupported(t));
        if (!mime) return;
        sourceBuffer = ms.addSourceBuffer(mime);
        ready = true;
        video.play().catch(() => {});
        pump();
      }, { once: true });
    }

    async function connect() {
      if (stopped || !active) return;
      try {
        const resp = await fetch(url + '&t=' + Date.now());
        if (!resp.ok || !resp.body) {
          connectTimer = window.setTimeout(connect, 2000);
          return;
        }
        const rd = resp.body.getReader();
        reader = rd;

        let buf = new Uint8Array(0);
        let pos = 0;
        const ensure = async (n: number) => {
          while (pos + n > buf.length) {
            const { done, value } = await rd.read();
            if (done) return false;
            const next = new Uint8Array(buf.length + value.length);
            next.set(buf, 0); next.set(value, buf.length);
            buf = next;
          }
          return true;
        };

        // init segment: 4-byte big-endian size + box
        if (!(await ensure(4))) { connectTimer = window.setTimeout(connect, 2000); return; }
        let size = (buf[pos] << 24) | ((buf[pos + 1] & 0xff) << 16) | ((buf[pos + 2] & 0xff) << 8) | (buf[pos + 3] & 0xff);
        pos += 4;
        if (!(await ensure(size))) { connectTimer = window.setTimeout(connect, 2000); return; }
        const init = buf.slice(pos, pos + size);
        pos += size;

        if (!mediaSource) setupMediaSource();
        appendSegment(init.buffer as ArrayBuffer);

        // media segments
        for (;;) {
          if (stopped) break;
          let ok = true;
          try { ok = await ensure(4); } catch { break; }
          if (!ok) break;
          size = (buf[pos] << 24) | ((buf[pos + 1] & 0xff) << 16) | ((buf[pos + 2] & 0xff) << 8) | (buf[pos + 3] & 0xff);
          pos += 4;
          if (size <= 0 || size > 8 * 1024 * 1024) break;
          try { ok = await ensure(size); } catch { break; }
          if (!ok) break;
          const frag = buf.slice(pos, pos + size);
          pos += size;
          appendSegment(frag.buffer as ArrayBuffer);
        }
      } catch { /* connection error */ }
      if (!stopped && active) connectTimer = window.setTimeout(connect, 1000);
    }

    connect();

    return () => {
      stopped = true;
      if (connectTimer !== null) clearTimeout(connectTimer);
      try { reader?.cancel(); } catch { /* ignore */ }
      try { if (mediaSource && mediaSource.readyState !== 'closed') mediaSource.close(); } catch { /* ignore */ }
      if (objectUrl && video.src.startsWith('blob:')) URL.revokeObjectURL(objectUrl);
    };
  }, [sockPath, active]);

  return (
    <div className="stream-wrap">
      <video ref={videoRef} controls autoPlay loop muted playsInline />
    </div>
  );
}