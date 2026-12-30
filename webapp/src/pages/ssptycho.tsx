import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { makePage, getCookie, setCookie } from '../lib/paths';
import {
  listFiles, setPathDir, readFile, writeFile, uploadFiles, runCommand,
  submitRecon, cancelJob, runPreprocessJob, pollRecon, streamLog,
} from '../lib/api';
import { notify, Section, Autocomplete, ConfigEditor, Field } from '../components/ui';
import { FolderPicker } from '../components/FolderPicker';
import { InspectOverlay } from '../components/InspectOverlay';
import { LiveStream } from '../components/LiveStream';
import { LogConsole } from '../components/LogConsole';

const { repo, getWorkpath, setWorkpath } = makePage('ssptycho');

// Reconstruction result images (mirrors ssptycho.js `ssptychoImages` + hardcoded labels).
const RECON_IMAGES: Array<[string, string]> = [
  ['recon_object_wave', 'Object Wave'],
  ['recon_grating', 'Grating Wave'],
  ['recon_pattern', 'Diffraction Pattern'],
  ['recon_pupil_wave', 'Pupil Wave'],
  ['recon_probe_wave', 'Probe Wave'],
];

export default function SsptychoPanel(): ReactNode {
  // ---- working folder ----
  const [workpath, setWorkpathState] = useState<string>(getWorkpath() ?? '');

  // ---- notes / config ----
  const [note, setNote] = useState('');
  const [ssptychoConfig, setSsptychoConfig] = useState('');

  // ---- dataset upload ----
  const [datasetNameInput, setDatasetNameInput] = useState('');
  const [uploadFiles, setUploadFiles] = useState<FileList | null>(null);

  // ---- processing config ----
  const [datasetName, setDatasetName] = useState('');
  const [datasetOptions, setDatasetOptions] = useState<string[]>([]);
  const [outputName, setOutputName] = useState('');
  const [bkg, setBkg] = useState('');
  const [pattern, setPattern] = useState('');
  const [gratings, setGratings] = useState('');
  const [fileOptions, setFileOptions] = useState<string[]>([]);
  const [nmerge, setNmerge] = useState('3');
  const [symmetric, setSymmetric] = useState(false);
  const [shiftx, setShiftx] = useState('0');
  const [shifty, setShifty] = useState('0');

  // ---- job state ----
  const [running, setRunning] = useState(false);
  const [log, setLog] = useState('');
  const [processLog, setProcessLog] = useState('');
  const ctrl = useRef<AbortController | null>(null);

  // ---- results / diagnostics / image tools ----
  const [diagImages, setDiagImages] = useState<string[]>([]);
  const [reloadTick, setReloadTick] = useState(Date.now());
  const [loadedTick, setLoadedTick] = useState(0);
  const [selectedImg, setSelectedImg] = useState<string>('recon_object_wave');
  const [inspectSrc, setInspectSrc] = useState<string | null>(null);
  const [degree, setDegree] = useState(0);
  const [flip, setFlip] = useState(1);

  // recon results are written to the config's outputDir; diagnostics use the output-name field
  const outDir = (ssptychoConfig.match(/outputDir\s*=\s*"([^"]*)"/)?.[1] ?? outputName.trim()).replace(/\/+$/, '');
  const reconSrc = useCallback(
    (id: string) => `${repo}${workpath}/${outDir}/${id}.jpg?t=${reloadTick}`,
    [workpath, outDir, reloadTick],
  );
  const transformStyle = selectedImg ? { transform: `rotate(${degree}deg) scaleX(${flip})` } : undefined;

  // ---- autocomplete sources ----
  const loadDatasetOptions = useCallback(() => {
    if (!workpath) return;
    listFiles(`cd ${repo}${workpath} ; ls -d */ 2>/dev/null | sed 's:/$::'`).then(setDatasetOptions).catch(() => {});
  }, [workpath]);
  const loadFileOptions = useCallback(() => {
    if (!workpath || !datasetName.trim()) return;
    listFiles(`cd ${repo}${workpath}/${datasetName.trim()} ; ls *.tif *.png 2>/dev/null`).then(setFileOptions).catch(() => {});
  }, [workpath, datasetName]);

  useEffect(() => { loadDatasetOptions(); }, [loadDatasetOptions]);
  useEffect(() => { const o = getCookie('ssptycho_outputname'); if (o) setOutputName(o); }, []);

  // ---- working folder: select / clear ----
  const loadFolderContent = async (name: string) => {
    await setPathDir(repo + name);
    const [cfg, logtxt] = await Promise.all([
      readFile(repo + name + '/ssptycho.cfg').catch(() => ''),
      readFile(repo + name + '/ExperimentLog.txt').catch(() => ''),
    ]);
    setSsptychoConfig(cfg); setNote(logtxt);
  };

  const selectFolder = async (v: string) => {
    const name = v.trim();
    if (!name) { notify('Please enter a valid folder path', 'error'); return; }
    setWorkpathState(name);
    setWorkpath(name);
    try {
      await loadFolderContent(name);
      notify('Working folder selected: ' + name, 'success');
    } catch (e) { notify('Error selecting folder: ' + (e as Error).message, 'error'); }
  };

  // Restore configs for the cookie-persisted work path on load.
  useEffect(() => { if (workpath) loadFolderContent(workpath).catch(() => {}); }, []);
  const clearWorkpath = () => { setWorkpathState(''); setWorkpath(''); };
  // Template files relevant to this (Single-Shot Ptychography) panel only.
  const SSPTYCHO_TEMPLATES = ['ssptycho.cfg', 'ExperimentLog.txt'];

  // ---- save helpers ----
  const saveToWork = async (filename: string, content: string) => {
    try { await writeFile(`${repo}${workpath}/${filename}`, content); notify('File saved to working directory', 'success'); }
    catch (e) { notify('Error saving file: ' + (e as Error).message, 'error'); }
  };
  const saveDefault = async (filename: string, content: string) => {
    try { await writeFile(`default/${filename}`, content); notify('Default saved', 'success'); }
    catch (e) { notify('Error saving default: ' + (e as Error).message, 'error'); }
  };

  // ---- dataset folder create / upload ----
  const createDataset = async () => {
    const name = datasetNameInput.trim();
    if (!name) { notify('Please enter a dataset name', 'error'); return; }
    try {
      await runCommand(`mkdir -p ${repo}${workpath}/${name}`);
      setDatasetName(name);
      notify(`Dataset folder created: ${name}`, 'success');
      loadDatasetOptions();
    } catch (e) { notify('Error creating dataset folder: ' + (e as Error).message, 'error'); }
  };
  const uploadDataset = async () => {
    const name = datasetNameInput.trim();
    if (!name) { notify('Please enter a dataset name first', 'error'); return; }
    const files = [...(uploadFiles ?? [])];
    if (!files.length) { notify('Please select files to upload', 'error'); return; }
    try {
      await runCommand(`mkdir -p ${repo}${workpath}/${name}`);
      await uploadFiles(`${repo}${workpath}/${name}/`, files);
      notify(`${files.length} file(s) uploaded successfully`, 'success');
      loadFileOptions();
    } catch (e) { notify('Error uploading files: ' + (e as Error).message, 'error'); }
  };

  // ---- diagnostics (representative logimage / autocorrelation pairs) ----
  const loadDiagnostics = useCallback(async (outputDir: string) => {
    if (!outputDir) return;
    try {
      const files = await listFiles(`cd ${repo}${workpath} && ls ${outputDir}/*_logimage.jpg ${outputDir}/*_autocorrelation.jpg 2>/dev/null | sort -V`);
      const logF = files.filter((f) => f.endsWith('_logimage.jpg'));
      const autoF = files.filter((f) => f.endsWith('_autocorrelation.jpg'));
      const pick = (arr: string[]) => (arr.length <= 3 ? arr : [arr[0], arr[Math.floor(arr.length / 2)], arr[arr.length - 1]]);
      setDiagImages([...pick(logF), ...pick(autoF)]);
    } catch { setDiagImages([]); }
  }, [workpath]);

  // ---- load reconstruction images from the output dir ----
  const loadImages = () => {
    const out = outputName.trim();
    if (!out) { notify('Please enter output directory name', 'error'); return; }
    setCookie('ssptycho_outputname', out);
    setReloadTick(Date.now());
    setLoadedTick((t) => t + 1);
    loadDiagnostics(out);
    notify('Images loaded from output directory', 'success');
  };

  const viewDataset = () => {
    const ds = datasetName.trim();
    if (!ds) { notify('Please select a dataset name', 'error'); return; }
    window.open(`${repo}${workpath}/${ds}`, '_blank');
  };

  // ---- process experimental data (process_ssptycho preprocess job) ----
  const processImages = async () => {
    const ds = datasetName.trim();
    const out = outputName.trim();
    if (!ds || !out) { notify('Please enter both dataset name and output name', 'error'); return; }
    if (!bkg.trim() || !pattern.trim() || !gratings.trim()) {
      notify('Please fill in Background, Pattern, and Gratings file names', 'error'); return;
    }
    try {
      setProcessLog('Processing…');
      const st = await runPreprocessJob('process_ssptycho', [
        `${repo}${workpath}/${ds}`, bkg.trim(), pattern.trim(), gratings.trim(),
        nmerge.trim() || '3', out, shiftx.trim() || '0', shifty.trim() || '0',
      ]);
      setProcessLog(st.logContent ?? '');
      if (st.status !== 'done') throw new Error(st.status === 'cancelled' ? 'job cancelled' : 'job ' + st.status);
      loadDiagnostics(out);
      notify('Data preparation completed', 'success');
    } catch (e) { notify('Error during data preparation: ' + (e as Error).message, 'error'); }
  };

  // ---- run / terminate single-shot ptychography reconstruction ----
  const runSsptycho = async () => {
    const out = outputName.trim();
    if (running) {
      ctrl.current?.abort();
      try { await cancelJob(`${repo}${workpath}`, 'ssptycho'); notify('Termination requested — job stops at next iteration', 'success'); }
      catch { notify('Termination error (process may have already finished)', 'error'); }
      setRunning(false);
      return;
    }
    if (!out) { notify('Enter output directory name first', 'error'); return; }
    try {
      await writeFile(`${repo}${workpath}/ssptycho.cfg`, ssptychoConfig);
      setRunning(true); setLog('');
      const c = new AbortController(); ctrl.current = c;
      const data = await submitRecon('ssptycho', `${repo}${workpath}/`);
      const queued = `Job #${data.id ?? '?'} queued on recon server`;
      notify(queued, 'success');
      setLog(queued + '\n');
      streamLog(`${repo}${workpath}`, 'ssptycho', (chunk) => setLog((l) => l + chunk), c.signal).catch(() => {});
      pollRecon(`${repo}${workpath}`, 'ssptycho', c.signal)
        .then(() => {
          setRunning(false);
          setReloadTick(Date.now());
          setLoadedTick((t) => t + 1);
          loadDiagnostics(out);
          notify('Reconstruction completed', 'success');
        })
        .catch(() => setRunning(false));
      notify('Reconstruction started! Live stream connecting...', 'success');
    } catch (e) { setRunning(false); notify('Failed to start reconstruction: ' + (e as Error).message, 'error'); }
  };

  return (
    <>
      {/* ---- Working folder ---- */}
      <Section title="Working Folder" defaultOpen>
        <FolderPicker repo={repo} workpath={workpath} templates={SSPTYCHO_TEMPLATES}
          onSelect={selectFolder} onCleared={clearWorkpath} />
      </Section>

      {/* ---- Experiment notes ---- */}
      <Section title="Experiment Notes">
        <ConfigEditor value={note} onChange={setNote} rows={6}
          onSave={() => saveToWork('ExperimentLog.txt', note)}
          onSaveDefault={() => saveDefault('ExperimentLog.txt', note)} />
      </Section>

      {/* ---- Process experimental data ---- */}
      <Section title="Process Experimental Data">
        <div className="subsection-title">Dataset Upload</div>
        <div className="dataset-card">
          <div className="row">
            <Field label="Dataset name"><input type="text" value={datasetNameInput} onChange={(e) => setDatasetNameInput(e.target.value)} placeholder="new dataset folder name" /></Field>
            <button type="button" className="btn ghost" onClick={createDataset}>Create Dataset Folder</button>
          </div>
          <Field label="Upload images (bkg, pattern, gratings, etc.)">
            <input type="file" multiple accept=".png,.tif,.tiff" onChange={(e) => setUploadFiles(e.target.files)} />
          </Field>
          <div className="btn-row"><button type="button" className="btn" onClick={uploadDataset}>Upload</button></div>
          <div className="muted">{'Dataset structure: datasetName/{bkg.png, pattern.png, gratings.png, ...}'}</div>
        </div>

        <div className="subsection-title">Processing Configuration</div>
        <div className="grid-2">
          <Field label="Raw data (dataset)">
            <div className="row">
              <Autocomplete value={datasetName} options={datasetOptions} onChange={(v) => { setDatasetName(v); loadFileOptions(); }} placeholder="select dataset" />
              <button type="button" className="btn ghost" onClick={viewDataset}>View Dataset Files</button>
            </div>
          </Field>
          <Field label="Processed (output name)">
            <div className="row">
              <input type="text" value={outputName} onChange={(e) => setOutputName(e.target.value)} placeholder="output directory name" />
              <button type="button" className="btn ghost" onClick={loadImages}>Load Images</button>
            </div>
          </Field>
        </div>
        <div className="grid-3">
          <Field label="Background"><Autocomplete value={bkg} options={fileOptions} onChange={setBkg} /></Field>
          <Field label="Pattern"><Autocomplete value={pattern} options={fileOptions} onChange={setPattern} /></Field>
          <Field label="Gratings"><Autocomplete value={gratings} options={fileOptions} onChange={setGratings} /></Field>
        </div>
        <div className="grid-3">
          <Field label="Merge factor">
            <select value={nmerge} onChange={(e) => setNmerge(e.target.value)}>
              {['1', '2', '3', '4', '5', '6', '7', '8'].map((v) => <option key={v} value={v}>{v === '1' ? 'Do not merge' : `${v}x${v}`}</option>)}
            </select>
          </Field>
          <Field label="Symmetric"><input type="checkbox" checked={symmetric} onChange={(e) => setSymmetric(e.target.checked)} /></Field>
          <Field label="Shift (x, y)">
            <div className="row">
              <input type="number" value={shiftx} onChange={(e) => setShiftx(e.target.value)} style={{ width: 70 }} />
              <input type="number" value={shifty} onChange={(e) => setShifty(e.target.value)} style={{ width: 70 }} />
            </div>
          </Field>
        </div>
        <div className="btn-row"><button type="button" className="btn danger" onClick={processImages}>Process Experimental Data</button></div>
        <LogConsole text={processLog} />

        <div className="subsection-title">Processed Image Diagnostics</div>
        <div className="image-grid">
          {diagImages.length === 0 && <div className="muted">Process images to see diagnostic outputs (logimage / autocorrelation)</div>}
          {diagImages.map((file) => (
            <figure key={file} className="image-figure" onDoubleClick={() => setInspectSrc(`${repo}${workpath}/${file}?t=${reloadTick}`)}>
              <img src={`${repo}${workpath}/${file}?t=${reloadTick}`} alt={file.split('/').pop()} />
              <figcaption className="caption">{file.split('/').pop()}</figcaption>
            </figure>
          ))}
        </div>
      </Section>

      {/* ---- Single-shot ptychography reconstruction ---- */}
      <Section title="Single-Shot Ptychography">
        <ConfigEditor value={ssptychoConfig} onChange={setSsptychoConfig} rows={10}
          onSave={() => saveToWork('ssptycho.cfg', ssptychoConfig)}
          onSaveDefault={() => saveDefault('ssptycho.cfg', ssptychoConfig)} />
        <div className="btn-row">
          <button type="button" className={`btn ${running ? 'warn' : 'danger'}`} onClick={runSsptycho}>
            {running ? 'Terminate Reconstruction' : 'Run Reconstruction'}
          </button>
        </div>

        <div className="subsection-title">Live Reconstruction</div>
        <div className="stream-log-grid">
          <div className="stream-panel">
            <div className="stream-header"><span className={`stream-status ${running ? 'live' : ''}`} />Live Stream</div>
            <LiveStream sockPath={`${repo}${workpath}/cdixx_stream.sock`} active={running} fallbackSrc={workpath ? `${repo}${workpath}/${outDir || 'out'}/recon_object.mp4` : undefined} />
          </div>
          <LogConsole text={log} className="log-console stream-log" />
        </div>

        <div className="subsection-title">Reconstruction Results</div>
        <div className="image-grid">
          {RECON_IMAGES.map(([id, cap]) => (
            <figure key={id} className={`image-figure ${selectedImg === id ? 'selected' : ''}`}
              onClick={() => setSelectedImg(id)}
              onDoubleClick={() => { if (loadedTick > 0) setInspectSrc(reconSrc(id)); }}>
              <img src={loadedTick > 0 ? reconSrc(id) : undefined} alt={cap} style={selectedImg === id ? transformStyle : undefined} />
              <figcaption className="caption">{cap}</figcaption>
            </figure>
          ))}
        </div>
      </Section>

      {/* ---- Floating image tools ---- */}
      <div className="floating-controls">
        <button type="button" className="btn ghost" onClick={() => setDegree((d) => (d + 90) % 360)}>Rotate 90°</button>
        <button type="button" className="btn ghost" onClick={() => setDegree((d) => (d + 180) % 360)}>Transpose</button>
        <button type="button" className="btn ghost" onClick={() => setFlip((f) => -f)}>Flip</button>
        <button type="button" className="btn ghost" onClick={() => { setDegree(0); setFlip(1); }}>Reset</button>
      </div>

      {inspectSrc && <InspectOverlay src={inspectSrc} onClose={() => setInspectSrc(null)} />}
    </>
  );
}