import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { makePage } from '../lib/paths';
import {
  listFiles, setPathDir, readFile, writeFile, uploadFiles, runCommand,
  submitRecon, cancelJob, runPreprocessJob, pollRecon, streamLog,
} from '../lib/api';
import { notify, Section, Autocomplete, ConfigEditor, Field } from '../components/ui';
import { InspectOverlay } from '../components/InspectOverlay';
import { LiveStream } from '../components/LiveStream';

const { repo, getWorkpath, setWorkpath } = makePage('index');

// Monochromatization result images (mirrors loadImage(): logimg / solved / residual_img).
const MONO_IMAGES: Array<[string, string]> = [
  ['mergedlog0.jpg', 'Monochromatization input'],
  ['solvedlog0.jpg', 'Solved monochromatic pattern'],
  ['residual_pulseGen.jpg', 'Residual of monochromatization'],
];
// CDI result images (mirrors loadImage(): recon_input / recon / recon_phase).
const CDI_IMAGES: Array<[string, string]> = [
  ['init_logpattern.jpg', 'CDI input'],
  ['recon_intensity_cropped.png', 'CDI reconstruction intensity'],
  ['recon_phase_cropped.png', 'CDI reconstruction phase'],
];

interface Dataset { bkg: string; img: string; out: string; shiftx: string; shifty: string }
// Defaults mirror the original layui page (shift 0, per-dataset output names).
const dataset = (out: string): Dataset => ({ bkg: '', img: '', out, shiftx: '0', shifty: '0' });

function PdfEmbed({ src, height = 300 }: { src: string; height?: number }): ReactNode {
  return <iframe className="pdf-embed" src={src} title="PDF viewer" style={{ height }} />;
}

export default function IndexPanel(): ReactNode {
  // ---- working folder ----
  const [workpath, setWorkpathState] = useState<string>(getWorkpath() ?? '');
  const [folders, setFolders] = useState<string[]>([]);
  const [foldersLoaded, setFoldersLoaded] = useState(false);
  const [folderQuery, setFolderQuery] = useState('');

  // ---- configs / notes ----
  const [note, setNote] = useState('');
  const [monoconfig, setMonoconfig] = useState('');
  const [cdiconfig, setCdiConfig] = useState('');

  // ---- dataset config ----
  const [idata, setIdata] = useState<'1' | '2'>('1');
  const [ds1, setDs1] = useState<Dataset>(dataset('broad_pattern'));
  const [ds2, setDs2] = useState<Dataset>(dataset('hene_pattern'));
  const [nmerge, setNmerge] = useState('3');
  const [symmetric, setSymmetric] = useState(false);

  // ---- autocomplete dictionaries ----
  const [bkgOptions, setBkgOptions] = useState<string[]>([]);
  const [patternOptions, setPatternOptions] = useState<string[]>([]);
  const [spectOptions, setSpectOptions] = useState<string[]>([]);
  const [runspectfile, setRunspectfile] = useState('');

  // ---- job state ----
  const [monoRunning, setMonoRunning] = useState(false);
  const [cdiRunning, setCdiRunning] = useState(false);
  const [prepareLog, setPrepareLog] = useState('');
  const [monoLog, setMonoLog] = useState('');
  const [cdiLog, setCdiLog] = useState('');
  const monoCtrl = useRef<AbortController | null>(null);
  const cdiCtrl = useRef<AbortController | null>(null);

  // ---- images / inspect / transform ----
  const [reloadTick, setReloadTick] = useState(Date.now());
  const [selectedImg, setSelectedImg] = useState<string | null>(null);
  const [inspectSrc, setInspectSrc] = useState<string | null>(null);
  const [degree, setDegree] = useState(0);
  const [flip, setFlip] = useState(1);

  const activeDs = idata === '1' ? ds1 : ds2;
  const setActiveDs = (patch: Partial<Dataset>) =>
    idata === '1' ? setDs1((d) => ({ ...d, ...patch })) : setDs2((d) => ({ ...d, ...patch }));

  const imgSrc = useCallback(
    (file: string) => `${repo}${workpath}/${file}?t=${reloadTick}`,
    [workpath, reloadTick],
  );
  const procSrc = useCallback(
    (file: string) => `${repo}${workpath}/${activeDs.out}/${file}?t=${reloadTick}`,
    [workpath, activeDs.out, reloadTick],
  );

  // ---- initial data loads ----
  const loadFolders = useCallback(() => {
    listFiles(`cd ${repo} && ls -dt */ 2>/dev/null`)
      .then((d) => { setFolders(d.map((x) => (x.endsWith('/') ? x.slice(0, -1) : x))); setFoldersLoaded(true); })
      .catch(() => setFoldersLoaded(true));
  }, []);

  const refreshFileOptions = useCallback(() => {
    if (!workpath) return;
    listFiles(`cd ${repo}${workpath} ; ls *.tif 2>/dev/null`)
      .then((d) => { setBkgOptions(d); setPatternOptions(d); })
      .catch(() => {});
    listFiles(`cd ${repo}spectrum ; ls 2>/dev/null`).then(setSpectOptions).catch(() => {});
  }, [workpath]);

  useEffect(() => { loadFolders(); refreshFileOptions(); }, [loadFolders, refreshFileOptions]);

  // ---- working folder: select / browse / create ----
  const selectFolder = async (v: string) => {
    const name = v.trim();
    if (!name) { notify('Please enter a valid folder path', 'error'); return; }
    setWorkpathState(name);
    setWorkpath(name);
    try {
      await setPathDir(repo + name);
      // load configs into the editors (mirrors setPath configFiles)
      const [pulse, logtxt, cdi] = await Promise.all([
        readFile(repo + name + '/pulse.cfg').catch(() => ''),
        readFile(repo + name + '/ExperimentLog.txt').catch(() => ''),
        readFile(repo + name + '/cdi.cfg').catch(() => ''),
      ]);
      setMonoconfig(pulse); setNote(logtxt); setCdiConfig(cdi);
      notify('Working folder selected: ' + name, 'success');
    } catch (e) {
      notify('Error selecting folder: ' + (e as Error).message, 'error');
    }
  };
  const browseFolder = () => {
    if (!workpath) { notify('Select a folder first', 'error'); return; }
    window.open(`${repo}${workpath}/`, '_blank');
  };
  // Template files relevant to this (Monochromatization & CDI) panel only.
  const CDI_TEMPLATES = ['cdi.cfg', 'pulse.cfg', 'ExperimentLog.txt'];
  const createFolder = async () => {
    const raw = window.prompt('New folder name:');
    if (raw === null) return;
    const name = raw.trim();
    if (!name) { notify('Folder name cannot be empty', 'error'); return; }
    try {
      const tpl = CDI_TEMPLATES.map((f) => `default/${f}`).join(' ');
      await runCommand(`mkdir -p ${repo}${name} && cp ${tpl} ${repo}${name}/`);
      await loadFolders();
      await selectFolder(name);
      notify(`Folder created (template copied): ${name}`, 'success');
    } catch (e) { notify('Error creating folder: ' + (e as Error).message, 'error'); }
  };
  const deleteFolder = async () => {
    if (!workpath) { notify('Select a folder to delete first', 'error'); return; }
    const ok = window.confirm(`Delete folder '${workpath}' and all its contents? This cannot be undone.`);
    if (!ok) return;
    try {
      await runCommand(`rm -rf ${repo}${workpath}`);
      setWorkpathState('');
      setWorkpath('');
      await loadFolders();
      notify(`Folder deleted: ${workpath}`, 'success');
    } catch (e) { notify('Error deleting folder: ' + (e as Error).message, 'error'); }
  };

  // ---- save handlers ----
  const saveToWork = async (filename: string, content: string) => {
    try { await writeFile(`${repo}${workpath}/${filename}`, content); notify('File saved to working directory', 'success'); }
    catch (e) { notify('Error saving file: ' + (e as Error).message, 'error'); }
  };
  const saveDefault = async (filename: string, content: string) => {
    try { await writeFile(`default/${filename}`, content); notify('Default saved', 'success'); }
    catch (e) { notify('Error saving default: ' + (e as Error).message, 'error'); }
  };

  // ---- uploads ----
  const uploadImages = async (bkgFiles: FileList | null, imgFiles: FileList | null) => {
    const files = [...(bkgFiles ?? []), ...(imgFiles ?? [])];
    if (!files.length) { notify('No images selected', 'error'); return; }
    try {
      await uploadFiles(`${repo}${workpath}/`, files);
      if (bkgFiles?.[0]) setActiveDs({ bkg: bkgFiles[0].name });
      if (imgFiles?.[0]) setActiveDs({ img: imgFiles[0].name });
      notify('Images uploaded successfully', 'success');
      refreshFileOptions();
    } catch (e) { notify('Error uploading images: ' + (e as Error).message, 'error'); }
  };
  const uploadSpectrum = async (files: FileList | null) => {
    if (!files?.length) { notify('No spectrum files selected', 'error'); return; }
    try {
      await uploadFiles(`${repo}spectrum/`, [...files]);
      setRunspectfile(files[0].name);
      notify('Spectrum files uploaded successfully', 'success');
    } catch (e) { notify('Error uploading spectrum: ' + (e as Error).message, 'error'); }
  };
  const uploadMisc = async (files: FileList | null) => {
    if (!files?.length) { notify('No files selected', 'error'); return; }
    try { await uploadFiles(`${repo}${workpath}/`, [...files]); notify('Files uploaded successfully', 'success'); }
    catch (e) { notify('Error uploading files: ' + (e as Error).message, 'error'); }
  };

  // ---- spectrum / prtf ----
  const setSpectrum = async () => {
    try {
      await runCommand(`./setSpectrum.sh ${repo}${workpath}/ ${repo} spectrum/${runspectfile}`);
      notify('Spectrum set', 'success');
    } catch (e) { notify('Error setting spectrum: ' + (e as Error).message, 'error'); }
  };
  const computePrtf = async () => {
    try {
      await runCommand(`./compute_prtf.sh ${repo}${workpath}/`);
      setReloadTick(Date.now());
      notify('PRTF computed successfully', 'success');
    } catch (e) { notify('Error computing PRTF: ' + (e as Error).message, 'error'); }
  };

  // ---- prepare (process_cdi preprocess job) ----
  const prepare = async () => {
    const bkg = activeDs.bkg.trim();
    const img = activeDs.img.trim();
    const out = activeDs.out.trim();
    if (!workpath) { notify('Confirm a working folder first', 'error'); return; }
    if (!bkg || !img) { notify('Select background and pattern images first', 'error'); return; }
    if (!out) { notify('Set an output name for this data set', 'error'); return; }
    const args = [
      `${repo}${workpath}/`, bkg, img, nmerge.trim() || '3', out,
      symmetric ? '1' : '0', activeDs.shiftx.trim() || '0', activeDs.shifty.trim() || '0',
    ];
    try {
      setPrepareLog('Preparing…');
      const st = await runPreprocessJob('process_cdi', args);
      setPrepareLog(st.logContent ?? '');
      setReloadTick(Date.now());
      if (st.status !== 'done') throw new Error(st.status === 'cancelled' ? 'cancelled' : (st.status ?? 'failed'));
      notify('Data preparation completed', 'success');
    } catch (e) { notify('Error during data preparation: ' + (e as Error).message, 'error'); }
  };

  // ---- mono / cdi job control ----
  const runMono = async () => {
    if (monoRunning) {
      monoCtrl.current?.abort();
      try { await cancelJob(`${repo}${workpath}`, 'mono'); notify('Termination requested', 'success'); } catch { /* ignore */ }
      setMonoRunning(false);
      return;
    }
    try {
      await writeFile(`${repo}${workpath}/pulse.cfg`, monoconfig);
      setMonoRunning(true); setMonoLog('');
      const ctrl = new AbortController(); monoCtrl.current = ctrl;
      const data = await submitRecon('mono', `${repo}${workpath}/`);
      notify(`Job #${data.id ?? '?'} queued on recon server`, 'success');
      streamLog(`${repo}${workpath}`, 'mono', (chunk) => setMonoLog((l) => l + chunk), ctrl.signal).catch(() => {});
      pollRecon(`${repo}${workpath}`, 'mono', ctrl.signal)
        .then(async () => {
          setMonoRunning(false);
          try { await runCommand(`./runPulseGnuplot.sh ${repo}${workpath}/`); } catch { /* ignore */ }
          setReloadTick(Date.now());
          notify('Monochromatization completed', 'success');
        })
        .catch(() => setMonoRunning(false));
    } catch (e) { setMonoRunning(false); notify('Mono start error: ' + (e as Error).message, 'error'); }
  };

  const runCdi = async () => {
    if (cdiRunning) {
      cdiCtrl.current?.abort();
      try { await cancelJob(`${repo}${workpath}`, 'cdi'); notify('Termination requested', 'success'); } catch { /* ignore */ }
      setCdiRunning(false);
      return;
    }
    try {
      await writeFile(`${repo}${workpath}/cdi.cfg`, cdiconfig);
      setCdiRunning(true); setCdiLog('');
      const ctrl = new AbortController(); cdiCtrl.current = ctrl;
      const data = await submitRecon('cdi', `${repo}${workpath}/`);
      notify(`Job #${data.id ?? '?'} queued on recon server`, 'success');
      streamLog(`${repo}${workpath}`, 'cdi', (chunk) => setCdiLog((l) => l + chunk), ctrl.signal).catch(() => {});
      pollRecon(`${repo}${workpath}`, 'cdi', ctrl.signal)
        .then(() => { setCdiRunning(false); setReloadTick(Date.now()); notify('CDI reconstruction completed', 'success'); })
        .catch(() => setCdiRunning(false));
    } catch (e) { setCdiRunning(false); notify('CDI start error: ' + (e as Error).message, 'error'); }
  };

  // ---- image transform helpers ----
  const transformStyle = selectedImg ? { transform: `rotate(${degree}deg) scaleX(${flip})` } : undefined;

  // ---- folder search filter ----
  const fq = folderQuery.trim().toLowerCase();
  const visibleFolders = fq ? folders.filter((f) => f.toLowerCase().includes(fq)) : folders;

  return (
    <>
      {/* ---- Working folder ---- */}
      <Section title="Working Folder" defaultOpen>
        <input type="search" className="folder-search" placeholder="Search folders..." value={folderQuery} onChange={(e) => setFolderQuery(e.target.value)} />
        <div className="folder-list">
          <button type="button" className="folder-item folder-add" onClick={createFolder} title="Create new folder">+</button>
          <button type="button" className="folder-item folder-del" onClick={deleteFolder} disabled={!workpath} title="Delete selected folder">-</button>
          {visibleFolders.length === 0 && <span className="muted">{!foldersLoaded ? 'Loading folders...' : (folderQuery.trim() ? 'No folders match' : 'No folders yet')}</span>}
          {visibleFolders.map((f) => (
            <button key={f} type="button"
              className={`folder-item ${workpath === f ? 'selected' : ''}`}
              onClick={() => selectFolder(f)}>
              {f}
            </button>
          ))}
        </div>
        <div className="path-bar">
          {workpath && <span className="muted path-link">Working Path: {repo}{workpath}</span>}
          <button type="button" className="btn ghost" onClick={browseFolder} disabled={!workpath}>Browse Folder</button>
          <button type="button" className="btn ghost" onClick={() => { setReloadTick(Date.now()); notify('Images reloaded', 'success'); }}>Reload</button>
        </div>
      </Section>

      {/* ---- Experiment notes ---- */}
      <Section title="Experiment Notes">
        <ConfigEditor value={note} onChange={setNote} rows={6}
          onSave={() => saveToWork('ExperimentLog.txt', note)}
          onSaveDefault={() => saveDefault('ExperimentLog.txt', note)} />
      </Section>

      {/* ---- Process Experimental Data ---- */}
      <Section title="Process Experimental Data">
        <div className="grid-2">
          <Field label="Background image(s)">
            <input type="file" accept=".tif,.tiff" multiple onChange={(e) => uploadImages(e.target.files, null)} />
          </Field>
          <Field label="Pattern image(s)">
            <input type="file" accept=".tif,.tiff" multiple onChange={(e) => uploadImages(null, e.target.files)} />
          </Field>
        </div>

        {(['1', '2'] as const).map((id) => {
          const ds = id === '1' ? ds1 : ds2;
          const setDs = (patch: Partial<Dataset>) => id === '1' ? setDs1((d) => ({ ...d, ...patch })) : setDs2((d) => ({ ...d, ...patch }));
          return (
            <div key={id} className={`dataset-card ${idata === id ? 'active' : ''}`} onClick={() => setIdata(id)}>
              <div className="row">
                <input type="radio" name="idata" checked={idata === id} onChange={() => setIdata(id)} />
                <strong>Data Set {id}</strong>
              </div>
              <div className="grid-2">
                <Field label="Background"><Autocomplete value={ds.bkg} options={bkgOptions} onChange={(v) => setDs({ bkg: v })} /></Field>
                <Field label="Pattern"><Autocomplete value={ds.img} options={patternOptions} onChange={(v) => setDs({ img: v })} /></Field>
                <Field label="Output name"><input type="text" value={ds.out} onChange={(e) => setDs({ out: e.target.value })} /></Field>
                <div className="grid-2">
                  <Field label="Shift X"><input type="number" value={ds.shiftx} onChange={(e) => setDs({ shiftx: e.target.value })} /></Field>
                  <Field label="Shift Y"><input type="number" value={ds.shifty} onChange={(e) => setDs({ shifty: e.target.value })} /></Field>
                </div>
              </div>
            </div>
          );
        })}

        <div className="grid-3">
          <Field label="Merge factor">
            <select value={nmerge} onChange={(e) => setNmerge(e.target.value)}>
              {['1', '2', '3', '4', '5', '6', '7', '8'].map((v) => (
                <option key={v} value={v}>{v === '1' ? 'Do not merge' : `${v}x${v}`}</option>
              ))}
            </select>
          </Field>
          <Field label="Symmetric"><input type="checkbox" checked={symmetric} onChange={(e) => setSymmetric(e.target.checked)} /></Field>
          <Field label="Spectrum file">
            <div className="row">
              <Autocomplete value={runspectfile} options={spectOptions} onChange={setRunspectfile} />
              <button type="button" className="btn ghost" onClick={setSpectrum}>Set</button>
            </div>
          </Field>
        </div>

        <div className="btn-row">
          <button type="button" className="btn" onClick={prepare}>Prepare</button>
        </div>
        {prepareLog && <div className="log-console">{prepareLog}</div>}

        <div className="image-grid">
          {[['bit.png', 'Thresholded Difference'], ['logimagemerged.jpg', 'Merged Log Image'], ['autocorrelation.jpg', 'Autocorrelation']].map(([f, cap]) => (
            <figure key={f} className="image-figure" onClick={() => setSelectedImg(f)} onDoubleClick={() => setInspectSrc(procSrc(f))}>
              <img src={procSrc(f)} alt={cap} style={selectedImg === f ? transformStyle : undefined} />
              <figcaption className="caption">{cap}</figcaption>
            </figure>
          ))}
        </div>

        <PdfEmbed src={imgSrc('spectra.pdf')} height={220} />

        <Field label="Other files">
          <input type="file" multiple onChange={(e) => uploadMisc(e.target.files)} />
        </Field>
      </Section>

      {/* ---- Monochromatization ---- */}
      <Section title="Monochromatization">
        <ConfigEditor value={monoconfig} onChange={setMonoconfig} rows={10}
          onSave={() => saveToWork('pulse.cfg', monoconfig)}
          onSaveDefault={() => saveDefault('pulse.cfg', monoconfig)} />
        <div className="btn-row">
          <button type="button" className={`btn ${monoRunning ? 'warn' : 'success'}`} onClick={runMono}>
            {monoRunning ? 'Terminate Monochromatization' : 'Run Monochromatization'}
          </button>
        </div>
        <div className="subsection-title">Live Monochromatization</div>
        <div className="stream-log-grid">
          <div className="stream-panel">
            <div className="stream-header"><span className={`stream-status ${monoRunning ? 'live' : ''}`} />Mono Live Stream</div>
            <LiveStream sockPath={`${repo}${workpath}/cdixx_stream.sock`} active={monoRunning} fallbackSrc={`${repo}${workpath}/recon_mono.mp4`} />
          </div>
          <div className="log-console stream-log">{monoLog || 'No log available'}</div>
        </div>
        <div className="subsection-title">Monochromatization Results</div>
        <div className="image-grid">
          {MONO_IMAGES.map(([f, cap]) => (
            <figure key={f} className="image-figure" onClick={() => setSelectedImg(f)} onDoubleClick={() => setInspectSrc(imgSrc(f))}>
              <img src={imgSrc(f)} alt={cap} style={selectedImg === f ? transformStyle : undefined} />
              <figcaption className="caption">{cap}</figcaption>
            </figure>
          ))}
        </div>
        <PdfEmbed src={imgSrc('residual_iter_pulseGen.pdf')} height={300} />
      </Section>

      {/* ---- CDI Reconstruction ---- */}
      <Section title="CDI Reconstruction">
        <ConfigEditor value={cdiconfig} onChange={setCdiConfig} rows={10}
          onSave={() => saveToWork('cdi.cfg', cdiconfig)}
          onSaveDefault={() => saveDefault('cdi.cfg', cdiconfig)} />
        <div className="btn-row">
          <button type="button" className={`btn ${cdiRunning ? 'warn' : 'danger'}`} onClick={runCdi}>
            {cdiRunning ? 'Terminate CDI' : 'Run CDI Reconstruction'}
          </button>
          <button type="button" className="btn ghost" onClick={computePrtf}>Compute PRTF</button>
        </div>
        <div className="subsection-title">Live Reconstruction</div>
        <div className="stream-log-grid">
          <div className="stream-panel">
            <div className="stream-header"><span className={`stream-status ${cdiRunning ? 'live' : ''}`} />Live Stream</div>
            <LiveStream sockPath={`${repo}${workpath}/cdixx_stream.sock`} active={cdiRunning} fallbackSrc={`${repo}${workpath}/recon_object.mp4`} />
          </div>
          <div className="log-console stream-log">{cdiLog || 'No log available'}</div>
        </div>
        <div className="subsection-title">CDI Reconstruction Results</div>
        <div className="image-grid">
          {CDI_IMAGES.map(([f, cap]) => (
            <figure key={f} className="image-figure" onClick={() => setSelectedImg(f)} onDoubleClick={() => setInspectSrc(imgSrc(f))}>
              <img src={imgSrc(f)} alt={cap} style={selectedImg === f ? transformStyle : undefined} />
              <figcaption className="caption">{cap}</figcaption>
            </figure>
          ))}
        </div>
        <PdfEmbed src={imgSrc('prtf.pdf')} height={300} />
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