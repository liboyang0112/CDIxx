// Live fMP4 stream over Media Source Extensions (ported from connectFMP4Stream in main.js).
// Streams live.php?sock=<path> while a job is active; tears down cleanly on stop/unmount.
import { useEffect, useRef, type ReactNode } from 'react';

const CODECS = [
  'video/mp4;codecs="hvc1.1.6.L93.90"',
  'video/mp4;codecs="hev1.1.6.L93.90"',
  'video/mp4;codecs="avc1.640028"',
  'video/mp4;codecs="avc1.42001f"',
];

interface Pipeline {
  mediaSource: MediaSource | null;
  sourceBuffer: SourceBuffer | null;
  reader: ReadableStreamDefaultReader<Uint8Array> | null;
  ready: boolean;
  stopped: boolean;
  connectTimer: number | null;
  monitorTimer: number | null;
  objectUrl: string | null;
}

export function LiveStream({ sockPath, active, onStatus }: {
  sockPath: string;
  active: boolean;
  onStatus?: (live: boolean) => void;
}): ReactNode {
  const videoRef = useRef<HTMLVideoElement>(null);
  const pipe = useRef<Pipeline | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;

    const state: Pipeline = {
      mediaSource: null, sourceBuffer: null, reader: null,
      ready: false, stopped: false, connectTimer: null, monitorTimer: null, objectUrl: null,
    };
    pipe.current = state;

    const url = 'live.php?sock=' + encodeURIComponent(sockPath);

    function appendSegment(data: ArrayBuffer) {
      if (state.stopped || !state.sourceBuffer || !state.ready) return;
      if (state.sourceBuffer.updating) return;
      state.sourceBuffer.addEventListener('updateend', () => {
        if (!state.stopped && video) video.currentTime = video.currentTime; // nudge to resume
      }, { once: true });
      try { state.sourceBuffer.appendBuffer(data); } catch { /* drop frame */ }
    }

    function setupMediaSource() {
      if (state.mediaSource && state.mediaSource.readyState !== 'closed') state.mediaSource.close();
      state.ready = false;
      state.sourceBuffer = null;
      const ms = new MediaSource();
      state.mediaSource = ms;
      state.objectUrl = URL.createObjectURL(ms);
      if (video) video.src = state.objectUrl;
      ms.addEventListener('sourceopen', () => {
        const mime = CODECS.find((t) => MediaSource.isTypeSupported(t));
        if (!mime || !video) return;
        state.sourceBuffer = ms.addSourceBuffer(mime);
        state.ready = true;
        onStatus?.(true);
        video.play().catch(() => {});
      }, { once: true });
    }

    async function connect() {
      if (state.stopped || !active) return;
      try {
        const resp = await fetch(url + '&t=' + Date.now());
        if (!resp.ok || !resp.body) {
          state.connectTimer = window.setTimeout(connect, 2000);
          return;
        }
        const reader = resp.body.getReader();
        state.reader = reader;

        let buf = new Uint8Array(0);
        let pos = 0;
        const ensure = async (n: number) => {
          while (pos + n > buf.length) {
            const { done, value } = await reader.read();
            if (done) return false;
            const next = new Uint8Array(buf.length + value.length);
            next.set(buf, 0); next.set(value, buf.length);
            buf = next;
          }
          return true;
        };

        // init segment: 4-byte big-endian size + box
        if (!(await ensure(4))) { state.connectTimer = window.setTimeout(connect, 2000); return; }
        let size = (buf[pos] << 24) | ((buf[pos + 1] & 0xff) << 16) | ((buf[pos + 2] & 0xff) << 8) | (buf[pos + 3] & 0xff);
        pos += 4;
        if (!(await ensure(size))) { state.connectTimer = window.setTimeout(connect, 2000); return; }
        const init = buf.slice(pos, pos + size);
        pos += size;

        if (!state.mediaSource) setupMediaSource();
        // wait for source buffer to be ready before appending init
        while (!state.ready && !state.stopped) await new Promise((r) => setTimeout(r, 10));
        if (state.stopped || !state.sourceBuffer) return;
        state.sourceBuffer.appendBuffer(init);

        // media segments
        for (;;) {
          if (state.stopped) break;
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
      if (!state.stopped && active) state.connectTimer = window.setTimeout(connect, 1000);
    }

    connect();

    return () => {
      state.stopped = true;
      if (state.connectTimer) clearTimeout(state.connectTimer);
      try { state.reader?.cancel(); } catch { /* ignore */ }
      try { if (state.mediaSource && state.mediaSource.readyState !== 'closed') state.mediaSource.close(); } catch { /* ignore */ }
      if (state.objectUrl && video?.src?.startsWith('blob:')) URL.revokeObjectURL(state.objectUrl);
      onStatus?.(false);
      pipe.current = null;
    };
  }, [sockPath, active]);

  return (
    <div className="stream-wrap">
      <video ref={videoRef} controls autoPlay muted playsInline />
    </div>
  );
}