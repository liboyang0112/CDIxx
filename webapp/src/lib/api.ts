// Typed client for the CDIxx PHP backend. Contracts verified against html/*.php.

async function text(url: string, init?: RequestInit): Promise<string> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error((await r.text().catch(() => '')) || `HTTP ${r.status}`);
  return r.text();
}

async function json<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((body as { error?: string }).error || `HTTP ${r.status}`);
  return body as T;
}

const postJSON = (url: string, body: unknown, init?: RequestInit) =>
  json<Record<string, unknown>>(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    ...init,
  });

// ---- runcommand.php: raw shell command -> filtered stdout lines ----
export async function runCommand(cmd: string): Promise<string[]> {
  const out = await text('runcommand.php', { method: 'POST', body: cmd });
  return out
    .split('\n')
    .map((s) => s.trim())
    .filter(
      (s) =>
        s &&
        !s.includes('Permission denied') &&
        !s.includes('No such file') &&
        !s.includes('cannot access'),
    );
}

export const listFiles = (cmd: string) => runCommand(cmd);

// ---- setpath.php / readfile.php / writefile.php ----
export const setPathDir = (path: string) => text('setpath.php', { method: 'POST', body: path });
export const readFile = (path: string) => text('readfile.php', { method: 'POST', body: path });
// writeFile writes relative to the web root; pass e.g. "images/CDI/exp/cdi.cfg" or "default/cdi.cfg".
export const writeFile = (path: string, content: string) =>
  text('writefile.php/' + path, { method: 'POST', body: content });

// ---- savefile.php: multipart upload into a directory ----
export async function uploadFiles(dir: string, files: File[]): Promise<void> {
  const fd = new FormData();
  fd.append('path', dir);
  for (const f of files) fd.append('files[]', f, f.name);
  await text('savefile.php', { method: 'POST', body: fd });
}

// Like uploadFiles but lets each file be stored under a chosen name
// (e.g. ptycho dataset: scan.txt / bkg.png regardless of the uploaded filename).
export async function uploadFilesNamed(
  dir: string,
  entries: Array<{ file: File; name?: string }>,
): Promise<void> {
  const fd = new FormData();
  fd.append('path', dir);
  for (const e of entries) fd.append('files[]', e.file, e.name ?? e.file.name);
  await text('savefile.php', { method: 'POST', body: fd });
}

// ---- job server (api_jobs.php) ----
export interface Job {
  id?: number;
  status?: string;
  logContent?: string;
  error?: string;
}

export interface ReconStatus {
  running: boolean;
  id: number | null;
  status: string;
  exitCode?: number;
  durationS?: number;
  log: string;
}

export const submitRecon = (job: string, workpath: string) =>
  postJSON('api_jobs.php', { job, workpath });

export const cancelJob = (workdir: string, type: string) =>
  postJSON('api_jobs.php', { action: 'cancel', workdir, type });

export const submitPreprocess = (job: string, args: string[]) =>
  postJSON('api_jobs.php', { job, args });

// Preprocess: submit then long-poll by id until a terminal state.
export async function runPreprocessJob(job: string, args: string[], timeoutMs = 900_000): Promise<Job> {
  const j = await submitPreprocess(job, args);
  const id = Number(j.id);
  if (!Number.isInteger(id) || id <= 0) {
    throw new Error(j.error ?? `recon server returned no usable job id: ${JSON.stringify(j)}`);
  }
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const st = await json<Job>(`api_jobs.php?id=${id}&wait=1`);
    if (st.status === 'done' || st.status === 'failed' || st.status === 'cancelled') return st;
  }
  throw new Error('preprocess job timed out');
}

// Recon: long-poll by workdir+type until the server reports running===false.
export async function pollRecon(workdir: string, type: string, signal?: AbortSignal): Promise<ReconStatus> {
  for (;;) {
    if (signal?.aborted) throw new DOMException('aborted', 'AbortError');
    try {
      const st = await json<ReconStatus>(
        `api_jobs.php?workdir=${encodeURIComponent(workdir)}&type=${encodeURIComponent(type)}&wait=1`,
        signal ? { signal } : undefined,
      );
      if (st.running === false) return st;
    } catch (e) {
      if (signal?.aborted || (e instanceof DOMException && e.name === 'AbortError')) throw e;
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
}

// log_stream.php: stream the job log as text chunks.
export async function streamLog(
  workdir: string,
  type: string,
  onText: (chunk: string) => void,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(
    `log_stream.php?workdir=${encodeURIComponent(workdir)}&type=${encodeURIComponent(type)}&_t=${Date.now()}`,
    signal ? { signal } : undefined,
  );
  if (!resp.ok || !resp.body) return;
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) onText(dec.decode(value, { stream: true }));
  }
}