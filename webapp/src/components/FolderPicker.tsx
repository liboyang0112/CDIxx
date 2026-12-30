import { useCallback, useEffect, useState } from 'react';
import { listFiles, runCommand } from '../lib/api';
import { notify } from '../components/ui';

interface FolderPickerProps {
  repo: string;
  workpath: string;
  templates: string[];                 // template files (in default/) copied on create
  onSelect: (name: string) => void | Promise<void>;  // parent selects/loads this folder
  onCleared: () => void;               // parent clears workpath (after delete)
  onReload?: () => void;               // optional panel-specific reload button
}

export function FolderPicker({ repo, workpath, templates, onSelect, onCleared, onReload }: FolderPickerProps) {
  const [folders, setFolders] = useState<string[]>([]);
  const [foldersLoaded, setFoldersLoaded] = useState(false);
  const [folderQuery, setFolderQuery] = useState('');

  const loadFolders = useCallback(() => {
    listFiles(`cd ${repo} && ls -dt */ 2>/dev/null`)
      .then((d) => { setFolders(d.map((x) => (x.endsWith('/') ? x.slice(0, -1) : x))); setFoldersLoaded(true); })
      .catch(() => setFoldersLoaded(true));
  }, [repo]);
  useEffect(() => { loadFolders(); }, [loadFolders]);

  const fq = folderQuery.trim().toLowerCase();
  const visibleFolders = fq ? folders.filter((f) => f.toLowerCase().includes(fq)) : folders;

  const createFolder = async () => {
    const raw = window.prompt('New folder name:');
    if (raw === null) return;
    const name = raw.trim();
    if (!name) { notify('Folder name cannot be empty', 'error'); return; }
    try {
      const tpl = templates.map((f) => `default/${f}`).join(' ');
      await runCommand(`mkdir -p ${repo}${name} && cp ${tpl} ${repo}${name}/`);
      await loadFolders();
      await onSelect(name);
      notify(`Folder created (template copied): ${name}`, 'success');
    } catch (e) { notify('Error creating folder: ' + (e as Error).message, 'error'); }
  };

  const deleteFolder = async () => {
    if (!workpath) { notify('Select a folder to delete first', 'error'); return; }
    const ok = window.confirm(`Delete folder '${workpath}' and all its contents? This cannot be undone.`);
    if (!ok) return;
    try {
      await runCommand(`rm -rf ${repo}${workpath}`);
      onCleared();
      await loadFolders();
      notify(`Folder deleted: ${workpath}`, 'success');
    } catch (e) { notify('Error deleting folder: ' + (e as Error).message, 'error'); }
  };

  const browseFolder = () => {
    if (!workpath) { notify('Select a folder first', 'error'); return; }
    window.open(`${repo}${workpath}/`, '_blank');
  };

  return (
    <>
      <input type="search" className="folder-search" placeholder="Search folders..." value={folderQuery} onChange={(e) => setFolderQuery(e.target.value)} />
      <div className="folder-list">
        <button type="button" className="folder-item folder-add" onClick={createFolder} title="Create new folder">+</button>
        <button type="button" className="folder-item folder-del" onClick={deleteFolder} disabled={!workpath} title="Delete selected folder">-</button>
        {visibleFolders.length === 0 && <span className="muted">{!foldersLoaded ? 'Loading folders...' : (folderQuery.trim() ? 'No folders match' : 'No folders yet')}</span>}
        {visibleFolders.map((f) => (
          <button key={f} type="button"
            className={`folder-item ${workpath === f ? 'selected' : ''}`}
            onClick={() => onSelect(f)}>
            {f}
          </button>
        ))}
      </div>
      <div className="path-bar">
        {workpath && <span className="muted path-link">Working Path: {repo}{workpath}</span>}
        <button type="button" className="btn ghost" onClick={browseFolder} disabled={!workpath}>Browse Folder</button>
        {onReload && <button type="button" className="btn ghost" onClick={onReload}>Reload</button>}
      </div>
    </>
  );
}
