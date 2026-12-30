// Live fMP4 stream over Media Source Extensions, with a saved-result-video fallback.
// Queues segments and drains on updateend (never dropped while the SourceBuffer is busy).
// Plays from the buffer start; once it falls MAX_LAG seconds behind the live edge it seeks to
// liveEdge - MAX_LAG (inside the buffered range, so no decode skip) to stay current. Trims played
// data and compacts the reader buffer to bound memory; detects stalls and reconnects cleanly.
import { useEffect, useRef, type ReactNode } from 'react';

const CODECS = [
  'video/mp4;codecs="hvc1.1.6.L93.90"',
  'video/mp4;codecs="hev1.1.6.L93.90"',
  'video/mp4;codecs="avc1.640028"',
  'video/mp4;codecs="avc1.42001f"',
];
const MAX_LAG = 3;      // seconds behind the live edge before catching up
const KEEP_BEHIND = 2;  // seconds of played history kept when trimming
const MONITOR_MS = 1000;

export function LiveStream({ sockPath, active, fallbackSrc }: {
  sockPath: string;
  active: boolean;
  fallbackSrc?: string;
}): ReactNode {
  const videoRef = useRef<HTMLVideoElement>(null);

  // Idle: play the saved result video.
  useEffect(() => {
    const video = videoRef.current;
    if (!video || active || !fallbackSrc) return;
    if (video.getAttribute('src') !== fallbackSrc) {
      video.src = fallbackSrc;
      video.play().catch(() => {});
    }
  }, [active, fallbackSrc]);

  // Running: stream live fMP4 through MSE.
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !active) return;

    let stopped = false;
    let ready = false;
    let initReceived = false;
    let mediaSource: MediaSource | null = null;
    let sourceBuffer: SourceBuffer | null = null;
    let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
    let connectTimer: number | null = null;
    let monitorTimer: number | null = null;
    let objectUrl: string | null = null;
    const pending: Uint8Array[] = [];
    let segCount = 0;
    let stuckCount = 0;
    let lastLiveEdge = 0;
    let forceSeek = false;

    const url = 'live.php?sock=' + encodeURIComponent(sockPath);

    // Drain the queue one fragment at a time, chaining on updateend.
    function pump() {
      if (stopped || !sourceBuffer || !ready) return;
      if (sourceBuffer.updating || pending.length === 0) return;
      const data = pending.shift()!;
      sourceBuffer.addEventListener('updateend', () => {
        if (stopped) return;
        segCount++;
        try {
          // begin playback at the buffer start on the first segments / after a reconnect
          if ((segCount === 2 || forceSeek) && sourceBuffer!.buffered.length > 0) {
            video.currentTime = sourceBuffer!.buffered.start(0);
            forceSeek = false;
          }
        } catch { /* ignore */ }
        pump();
      }, { once: true });
      try { sourceBuffer.appendBuffer(data); } catch { /* quota error — drop this fragment */ }
    }

    function appendSegment(data: Uint8Array) {
      if (stopped) return;
      pending.push(data);   // queue — never dropped while the buffer is busy
      pump();
    }

    // Empty the SourceBuffer (used before re-appending a fresh init on reconnect).
    function clearBuffer(): Promise<void> {
      return new Promise((resolve) => {
        if (!sourceBuffer || sourceBuffer.buffered.length === 0) { resolve(); return; }
        const doRemove = () => {
          try { sourceBuffer!.remove(0, Infinity); } catch { /* ignore */ }
          sourceBuffer!.addEventListener('updateend', () => resolve(), { once: true });
        };
        if (sourceBuffer.updating) sourceBuffer.addEventListener('updateend', doRemove, { once: true });
        else doRemove();
      });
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

    function scheduleReconnect() {
      if (!stopped && active) connectTimer = window.setTimeout(connect, 1000);
    }

    async function connect() {
      if (stopped || !active) return;
      try {
        const resp = await fetch(url + '&t=' + Date.now());
        if (!resp.ok || !resp.body) { scheduleReconnect(); return; }
        const rd = resp.body.getReader();
        reader = rd;

        let buf = new Uint8Array(0);
        let pos = 0;
        // Drop consumed bytes so the read buffer doesn't grow without bound.
        const compact = () => { if (pos > 65536) { buf = buf.slice(pos); pos = 0; } };
        const ensure = async (n: number) => {
          while (pos + n > buf.length) {
            compact();
            const { done, value } = await rd.read();
            if (done) return false;
            const next = new Uint8Array(buf.length + value.length);
            next.set(buf, 0); next.set(value, buf.length);
            buf = next;
          }
          return true;
        };

        // init segment: 4-byte big-endian size + box
        if (!(await ensure(4))) { scheduleReconnect(); return; }
        let size = (buf[pos] << 24) | ((buf[pos + 1] & 0xff) << 16) | ((buf[pos + 2] & 0xff) << 8) | (buf[pos + 3] & 0xff);
        pos += 4;
        if (!(await ensure(size))) { scheduleReconnect(); return; }
        const init = buf.slice(pos, pos + size);
        pos += size;

        if (!initReceived) {
          setupMediaSource();
          appendSegment(init);
          initReceived = true;
        } else {
          // reconnect: reset state, empty the buffer, re-append the fresh init (new PTS starts at 0)
          segCount = 0; stuckCount = 0; lastLiveEdge = 0; forceSeek = true;
          pending.length = 0;
          await clearBuffer();
          appendSegment(init);
        }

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
          appendSegment(frag);
        }
      } catch { /* connection error */ }
      scheduleReconnect();
    }

    // Monitor: recover stalls, bound latency and memory.
    monitorTimer = window.setInterval(() => {
      if (stopped || !sourceBuffer || !ready) return;
      const buf = sourceBuffer.buffered;
      if (buf.length === 0) return;
      const liveEdge = buf.end(buf.length - 1);

      // stall detection: live edge stopped advancing → force a reconnect
      if (segCount > 30 && liveEdge <= lastLiveEdge + 0.5) {
        if (++stuckCount >= 2) { try { reader?.cancel(); } catch { /* ignore */ } }
      } else stuckCount = 0;
      lastLiveEdge = liveEdge;

      // latency: play from the buffer start, but catch up when too far behind the live edge
      if (video.currentTime < buf.start(0)) {
        video.currentTime = buf.start(0);
      } else if (liveEdge - video.currentTime > MAX_LAG) {
        video.currentTime = Math.max(buf.start(0), liveEdge - MAX_LAG);
      }

      // memory: drop played data well behind the playhead
      const trimTo = Math.max(buf.start(0), video.currentTime - KEEP_BEHIND);
      if (trimTo > buf.start(0) + 0.1 && !sourceBuffer.updating) {
        try { sourceBuffer.remove(0, trimTo); } catch { /* ignore */ }
      }

      if (video.paused) video.play().catch(() => {});
    }, MONITOR_MS);

    connect();

    return () => {
      stopped = true;
      if (connectTimer !== null) clearTimeout(connectTimer);
      if (monitorTimer !== null) clearInterval(monitorTimer);
      try { reader?.cancel(); } catch { /* ignore */ }
      try { if (mediaSource && mediaSource.readyState !== 'closed') mediaSource.close(); } catch { /* ignore */ }
      if (objectUrl && video.src.startsWith('blob:')) URL.revokeObjectURL(objectUrl);
    };
  }, [sockPath, active]);

  return (
    <div className="stream-wrap">
      <video ref={videoRef} controls autoPlay muted playsInline />
    </div>
  );
}