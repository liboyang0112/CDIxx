// ==================== Configuration ====================
const url_cmd = "runcommand.php";
const url_jobs = "api_jobs.php";

// Preprocessing via the job server: submit an in-process job, then long-poll (wait=1) until it finishes.
async function runPreprocessJob(job, args) {
    const resp = await fetch(url_jobs, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job, args })
    });
    const j = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(j.error || ('HTTP ' + resp.status));
    // long-poll: each request is held by the server until the job's state changes and wakes at completion.
    const t0 = Date.now();
    while (Date.now() - t0 < 900000) { // up to ~15 min
        const st = await (await fetch(url_jobs + '?id=' + j.id + '&wait=1')).json();
        if (st.status === 'done' || st.status === 'failed' || st.status === 'cancelled') return st;
    }
    throw new Error('preprocess job timed out');
}
const _pageName = window.location.pathname.split('/').pop().replace('.html', '');
const _repoMap = { 'index': 'images/CDI/', 'ssptycho': 'images/ssptycho/', 'ptycho': 'images/ptycho/', 'multi_ptycho': 'images/multi_ptycho/' };
const repo = _repoMap[_pageName] || 'images/CDI/';
const _cookieMap = { 'index': 'cdiworkpath', 'ssptycho': 'ssptychoworkpath', 'ptycho': 'ptychoworkpath', 'multi_ptycho': 'multiptychoworkpath' };
const cookieName = _cookieMap[_pageName] || 'cdiworkpath';

// Get workpath from the appropriate cookie
let workpath = document.cookie.split("; ").find((row) => row.startsWith(cookieName + "="))?.split("=")[1];

// ===== Cookie Utilities =====
function setCookie(name, value, days = 30, path = '/') {
  const expires = new Date();
  expires.setTime(expires.getTime() + (days * 24 * 60 * 60 * 1000));
  document.cookie = `${name}=${encodeURIComponent(value)};expires=${expires.toUTCString()};path=${path};SameSite=Lax`;
}

function getCookie(name) {
  const match = document.cookie.match(new RegExp('(^| )' + name + '=([^;]+)'));
  return match ? decodeURIComponent(match[2]) : null;
}

function clearCookie(name, path = '/') {
  document.cookie = `${name}=;expires=Thu, 01 Jan 1970 00:00:00 GMT;path=${path}`;
}

window.hlsInstances = window.hlsInstances || {};
window.reconstructionState = {
  isRunning: false,
  streamTimeout: null,
  outputName: null
};


let autoFillDictionary = {
    "path": [],
    "bkg": [],
    "pattern": [],
    "spect": [],
    "ptycho_dataset": [],
    "dataset": []
};

const imageNames = {
    'recon': 'CDI Reconstruction',
    'recon_phase': 'Reconstruction Phase',
    'recon_input': 'CDI Input',
    'solved': 'Solved Pattern',
    'residual_img': 'Residual Image',
    'logimg': 'Log Image',
    'proc_bit': 'Thresholded Difference',
    'proc_merged': 'Merged Log Image',
    'proc_autocorr': 'Autocorrelation',
    'recon_pupil_proj': 'Pupil Projection',
    'recon_pupil': 'Recon Pupil',
    'recon_pupil_b4_proj': 'Pupil Before Projection',
    'ptycho_afterIterwave': 'Reconstructed Object',
    'ptycho_probe_afterIter': 'Reconstructed Probe',
    'recon_object_wave': 'Recon Object Wave',
    'recon_intensity': 'Recon Intensity',
    'obj_freq': 'Object Frequency',
    'recon_probe_wave': 'Recon Probe Wave',
    'recon_lowres': 'Recon Low Resolution',
    'ptycho_afterIterwave0': 'Reconstructed Object (λ0)',
    'ptycho_afterIterwave1': 'Reconstructed Object (λ1)',
    'recon_pupil_0': 'Recon Pupil (λ0)',
    'recon_pupil_1': 'Recon Pupil (λ1)',
    'ptycho_probe_afterIter_0': 'Reconstructed Probe (λ0)',
    'ptycho_probe_afterIter_1': 'Reconstructed Probe (λ1)'
};

// ==================== Utility Functions ====================
function showNotification(content, type = 'info') {
    const icon = type === 'success' ? 1 : (type === 'error' ? 2 : 0);
    layui.layer.msg(content, {
        icon: icon,
        time: 2000,
        shade: 0,  // Remove blocking overlay
        offset: '15px',  // Position at top
        anim: 1,  // Slide down animation
        shadeClose: false
    });
}

function setLoading(buttonId) {
    const button = document.getElementById(buttonId);
    if (button) button.disabled = true;
    layui.layer.load(1, {shade: [0.3, '#000']});
}

function clearLoading(buttonId) {
    const button = document.getElementById(buttonId);
    if (button) button.disabled = false;
    layui.layer.closeAll('loading');
}

function getTimestamp() {
    return new Date().getTime();
}

// ==================== File Operations ====================
function listFiles(comd) {
    return fetch(url_cmd, {
        method: 'POST',
        body: comd,
    }).then(response => {
        return response.text();
    }).then(data => {
        // Filter out empty lines and common unwanted entries
        return data.split("\n")
            .filter(item => item.trim() !== '')
            .filter(item => !item.includes('Permission denied'))
            .filter(item => !item.includes('No such file'))
            .filter(item => !item.includes('cannot access'));
    });
}

function saveTextToFile(buttonID, filename, contentId) {
    const button = document.getElementById(buttonID);
    button.addEventListener('click', async () => {
        button.disabled = true;
        const url_write = "writefile.php/";
        try {
            const response = await fetch(url_write + filename, {
                method: 'POST',
                body: document.getElementById(contentId).value
            });
            const data = await response.text();
            button.disabled = false;
            showNotification('File saved successfully', 'success');
        } catch (error) {
            button.disabled = false;
            showNotification('Error saving file: ' + error, 'error');
        }
    });
}

function saveTextToWorkingDir(buttonID, filename, contentId, basePath = repo) {
    const button = document.getElementById(buttonID);
    button.addEventListener('click', async () => {
        button.disabled = true;
        const url_write = "writefile.php/";
        const path = basePath + (document.getElementById('path')?.value || workpath);
        try {
            const response = await fetch(url_write + path + "/" + filename, {
                method: 'POST',
                body: document.getElementById(contentId).value
            });
            const data = await response.text();
            button.disabled = false;
            showNotification('File saved to working directory', 'success');
        } catch (error) {
            button.disabled = false;
            showNotification('Error saving file: ' + error, 'error');
        }
    });
}

async function saveConfig(filename, contentId) {
    const content = document.getElementById(contentId)?.value;
    if (content === undefined) return;
    const path = repo + (document.getElementById('path')?.value || workpath) + "/";
    try {
        await fetch("writefile.php/" + path + filename, {
            method: 'POST',
            body: content
        });
    } catch (e) {
        console.warn('Failed to auto-save ' + filename + ':', e);
    }
}

// ==================== Path Management ====================
function setPath(path, configFiles = {}) {
    const url_path = "setpath.php";
    const url_read = "readfile.php";
    
    if (!path || path.trim() === "") {
        document.getElementById('showpath').innerText = "Path not filled, please fill the text before click confirm";
        showNotification('Please enter a valid folder path', 'error');
        return;
    }
    
    path = repo + path;
    const ele = document.getElementById('showpath');
    ele.href = path;
    ele.innerText = "Working Path: " + path;
    
    // Save to the correct cookie
    document.cookie = cookieName + '=' + path.replace(repo, '') + '; path=/';
    
    fetch(url_path, {
        method: 'POST',
        body: path
    }).then(() => {
        // Load configuration files
        Object.entries(configFiles).forEach(([filename, elementId]) => {
            fetch(url_read, {
                method: 'POST',
                body: path + "/" + filename
            }).then(response => response.text())
              .then(data => {
                  if (document.getElementById(elementId)) {
                      document.getElementById(elementId).value = data;
                  }
              })
              .catch(error => console.error('Error loading config:', filename, error));
        });
    });
}

// ==================== Autocomplete ====================
function autocomplete(inp, dictName) {
    let currentFocus;
    
    inp.addEventListener("input", function() {
        const arr = autoFillDictionary[dictName];
        let a, b, i, val = this.value;
        closeAllLists();
        
        if (!val) return false;
        
        currentFocus = -1;
        a = document.createElement("DIV");
        a.setAttribute("id", this.id + "autocomplete-list");
        a.setAttribute("class", "autocomplete-items");
        this.parentNode.appendChild(a);
        
        let matches = 0;
        for (i = 0; i < arr.length; i++) {
            if (arr[i] && arr[i].substr(0, val.length).toUpperCase() == val.toUpperCase()) {
                matches++;
                b = document.createElement("DIV");
                b.innerHTML = "<strong>" + arr[i].substr(0, val.length) + "</strong>";
                b.innerHTML += arr[i].substr(val.length);
                b.innerHTML += "<input type='hidden' value='" + arr[i] + "'>";
                b.addEventListener("click", function(e) {
                    inp.value = this.getElementsByTagName("input")[0].value;
                    inp.dispatchEvent(new Event('change'));
                    closeAllLists();
                });
                a.appendChild(b);
            }
        }
        
        if (matches === 0) {
            b = document.createElement("DIV");
            b.innerHTML = "<em>No matches found</em>";
            b.style.padding = "8px 12px";
            b.style.color = "#999";
            a.appendChild(b);
        }
    });
    
    inp.addEventListener("keydown", function(e) {
        const x = document.getElementById(this.id + "autocomplete-list");
        if (!x) return;
        
        const items = x.getElementsByTagName("div");
        if (e.keyCode == 40) {
            currentFocus++;
            addActive(items);
        } else if (e.keyCode == 38) {
            currentFocus--;
            addActive(items);
        } else if (e.keyCode == 13) {
            e.preventDefault();
            if (currentFocus > -1 && items[currentFocus]) {
                items[currentFocus].click();
            }
        }
    });
    
    function addActive(x) {
        if (!x) return false;
        removeActive(x);
        if (currentFocus >= x.length) currentFocus = 0;
        if (currentFocus < 0) currentFocus = (x.length - 1);
        x[currentFocus].classList.add("autocomplete-active");
    }
    
    function removeActive(x) {
        for (let i = 0; i < x.length; i++) {
            x[i].classList.remove("autocomplete-active");
        }
    }
    
    function closeAllLists(elmnt) {
        const x = document.getElementsByClassName("autocomplete-items");
        for (let i = 0; i < x.length; i++) {
            if (elmnt != x[i] && elmnt != inp) {
                x[i].parentNode.removeChild(x[i]);
            }
        }
    }
    
    document.addEventListener("click", function(e) {
        closeAllLists(e.target);
    });
}

// ==================== Image Selection & Transformation ====================
let degree = 0;
let flip = 1;
let operateImage = "recon";

function selectListenerWithInspect(imageid) {
    const imgElement = document.getElementById(imageid);
    if (!imgElement) return;
    
    // Track double-click state
    let clickTimer = null;
    const DOUBLE_CLICK_DELAY = 20;
    
    imgElement.addEventListener('click', function(e) {
        // Prevent if clicking on controls
        if (e.target.closest('.floating-controls')) return;
        
        // Clear any existing timer
        if (clickTimer) {
            clearTimeout(clickTimer);
            clickTimer = null;
            return; // This is a double-click, handled below
        }
        
        // Set timer for single click
        clickTimer = setTimeout(() => {
            clickTimer = null;
            
            // Single click: select image
            document.querySelectorAll('.image-container img, .recon-images-container img').forEach(img => {
                img.classList.remove('selected');
            });
            this.classList.add('selected');
            
            operateImage = imageid;
            if (document.getElementById('active-image-name')) {
                document.getElementById('active-image-name').textContent = imageNames[imageid] || imageid;
            }
        }, DOUBLE_CLICK_DELAY);
    });
    
    imgElement.addEventListener('dblclick', function(e) {
        e.preventDefault();
        e.stopPropagation();
        
        // Clear the single-click timer
        if (clickTimer) {
            clearTimeout(clickTimer);
            clickTimer = null;
        }
        
        // Double click: open preview
        enableInspectMode(this);
    });
}

function resetImageTransforms() {
    document.querySelectorAll('.image-container img, .recon-images-container img').forEach(img => {
        img.style.transform = "";
    });
}

// ==================== Reconstruction image captions ====================
function renderReconCaptions() {
    document.querySelectorAll('.image-container img, .recon-images-container img').forEach(img => {
        const existingLabel = img.nextElementSibling && img.nextElementSibling.classList.contains('recon-label') ? img.nextElementSibling : null;
        if (existingLabel) { img.parentElement.classList.add('recon-figure'); return; }
        const name = imageNames[img.id];
        if (!name || img.closest('.recon-figure')) return;
        const figure = document.createElement('div');
        figure.className = 'recon-figure';
        img.parentNode.insertBefore(figure, img);
        figure.appendChild(img);
        const label = document.createElement('div');
        label.className = 'recon-label';
        label.textContent = name;
        figure.appendChild(label);
    });
}
document.addEventListener('DOMContentLoaded', renderReconCaptions);

// ==================== Image Inspection Mode ====================
let inspectMode = false;
let inspectImageElement = null;
let offsetX = 0, offsetY = 0;
let isDragging = false;
let dragStartX = 0, dragStartY = 0;

function enableInspectMode(imgElement) {
    const overlay = document.getElementById('inspectOverlay');
    inspectImageElement = document.getElementById('inspectImage');
    
    if (!overlay || !inspectImageElement) return;
    
    overlay.style.display = 'block';
    inspectMode = true;
    
    inspectImageElement.onload = function() {
        positionImageCenter();
    };
    
    inspectImageElement.src = imgElement.src;
    
    overlay.addEventListener('mousedown', startDrag);
    document.addEventListener('mousemove', dragImage);
    document.addEventListener('mouseup', stopDrag);
    document.addEventListener('keydown', handleKeydown);
    
    const closeBtn = document.getElementById('closeInspect');
    if (closeBtn) {
        closeBtn.onclick = disableInspectMode;
    }
}

function disableInspectMode() {
    const overlay = document.getElementById('inspectOverlay');
    if (!overlay) return;
    
    overlay.style.display = 'none';
    inspectMode = false;
    
    overlay.removeEventListener('mousedown', startDrag);
    document.removeEventListener('mousemove', dragImage);
    document.removeEventListener('mouseup', stopDrag);
    document.removeEventListener('keydown', handleKeydown);
    
    const closeBtn = document.getElementById('closeInspect');
    if (closeBtn) {
        closeBtn.onclick = null;
    }
}

function positionImageCenter() {
    if (!inspectImageElement || !inspectImageElement.naturalWidth) return;
    
    const containerWidth = window.innerWidth;
    const containerHeight = window.innerHeight;
    const imgWidth = inspectImageElement.naturalWidth;
    const imgHeight = inspectImageElement.naturalHeight;
    
    const scaleX = containerWidth / imgWidth;
    const scaleY = containerHeight / imgHeight;
    const scale = Math.max(scaleX, scaleY, 1);
    
    offsetX = (containerWidth - imgWidth * scale) / 2;
    offsetY = (containerHeight - imgHeight * scale) / 2;
    updateImageTransform();
}

function startDrag(e) {
    if (e.target.id === 'closeInspect') return;
    e.preventDefault();
    isDragging = true;
    dragStartX = e.clientX - offsetX;
    dragStartY = e.clientY - offsetY;
    document.getElementById('inspectOverlay').style.cursor = 'grabbing';
}

function dragImage(e) {
    if (!isDragging || !inspectMode) return;
    e.preventDefault();
    offsetX = e.clientX - dragStartX;
    offsetY = e.clientY - dragStartY;
    updateImageTransform();
}

function stopDrag() {
    isDragging = false;
    if (document.getElementById('inspectOverlay')) {
        document.getElementById('inspectOverlay').style.cursor = 'grab';
    }
}

function handleKeydown(e) {
    if (e.key === 'Escape') {
        disableInspectMode();
    }
}

function updateImageTransform() {
    if (!inspectImageElement || !inspectImageElement.naturalWidth) return;
    
    const containerWidth = window.innerWidth;
    const containerHeight = window.innerHeight;
    const imgWidth = inspectImageElement.naturalWidth;
    const imgHeight = inspectImageElement.naturalHeight;
    
    const scaleX = containerWidth / imgWidth;
    const scaleY = containerHeight / imgHeight;
    const scale = Math.max(scaleX, scaleY, 1);
    
    inspectImageElement.style.transform = `translate(${offsetX}px, ${offsetY}px) scale(${scale})`;
}

// ==================== Image Transformations ====================
function rotateImage(degrees) {
    degree = (degree + degrees) % 360;
    applyTransform();
    showNotification(`Rotated to ${degree}°`, 'success');
}

function transposeImage() {
    degree = (degree + 180) % 360;
    applyTransform();
    showNotification('Transposed', 'success');
}

function flipImage() {
    flip *= -1;
    applyTransform();
    showNotification('Flipped horizontally', 'success');
}

function resetImage() {
    flip = 1;
    degree = 0;
    applyTransform();
    if (document.getElementById(operateImage)) {
        document.getElementById(operateImage).classList.add('selected');
    }
    showNotification('Image reset to original state', 'success');
}

function applyTransform() {
    const img = document.getElementById(operateImage);
    if (img) {
        img.style.transform = `rotate(${degree}deg) scaleX(${flip})`;
    }
}

// ==================== Shared Polling & Streaming ====================
let _pollAbort = null;
const _sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function startPolling(workdir, type, logElId, onComplete) {
    stopPolling();
    const ctrl = new AbortController();
    _pollAbort = ctrl;
    const wd = encodeURIComponent(workdir), tp = encodeURIComponent(type);

    // STREAM concern — deliver the job log as it is written. Pure delivery: this loop never decides
    // whether the job is done; it appends bytes until the stream ends or we are aborted.
    (async () => {
        try {
            const resp = await fetch(`log_stream.php?workdir=${wd}&type=${tp}&_t=${Date.now()}`, { signal: ctrl.signal });
            if (!resp.ok) return;
            const logEl = document.getElementById(logElId);
            if (logEl) logEl.textContent = '';
            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                if (logEl && value) {
                    const text = decoder.decode(value, { stream: true });
                    const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 20;
                    logEl.appendChild(document.createTextNode(text));
                    if (atBottom) logEl.scrollTop = logEl.scrollHeight;
                }
            }
        } catch (e) {
            if (!ctrl.signal.aborted) console.error('Log stream error:', e);
        }
    })();

    // JOB concern — completion is answered by the server, not by the stream. wait=1 is a notify-driven
    // long-poll: it holds until the job's state changes and wakes instantly at completion. Re-issue only
    // when it comes back still-running (a state change or the 5s cap) — no fixed interval.
    (async () => {
        while (!ctrl.signal.aborted) {
            try {
                const st = await fetch(`api_jobs.php?workdir=${wd}&type=${tp}&wait=1&_t=${Date.now()}`, { signal: ctrl.signal });
                if (!st.ok) { await _sleep(700); continue; }
                const data = await st.json();
                if (data.running === false) {          // server reports a terminal state
                    const logEl = document.getElementById(logElId);
                    if (logEl && typeof data.log === 'string' && data.log.length) {
                        logEl.textContent = data.log;  // full log guaranteed, even if streaming lost the race on fast jobs
                        logEl.scrollTop = logEl.scrollHeight;
                    }
                    stopPolling();
                    if (onComplete) onComplete();
                    return;
                }
                // still running: re-issue immediately (notify-driven)
            } catch (e) {
                if (ctrl.signal.aborted) return;
                console.error('Job status error:', e);
                await _sleep(1000);
            }
        }
    })();
}

function stopPolling() {
    if (_pollAbort) { _pollAbort.abort(); _pollAbort = null; }
}

function connectMJPEGStream(imgId, videoId, sockPath) {
    const img = document.getElementById(imgId);
    const videoEl = document.getElementById(videoId);
    let connected = false;

    // Show img immediately, hide video
    img.style.display = 'block';
    videoEl.style.display = 'none';

    const tryConnect = () => {
        if (!window.reconstructionState.isRunning) return;
        img.src = 'live.php?sock=' + encodeURIComponent(sockPath) + '&t=' + Date.now();
    };

    img.onload = () => {
        connected = true;
        const statusEl = document.getElementById('streamStatus');
        if (statusEl) statusEl.style.background = '#4caf50';
    };
    img.onerror = () => {
        if (connected) return;
        if (window.reconstructionState.isRunning) {
            setTimeout(tryConnect, 2000);
        }
    };

    tryConnect();
}

function showFallbackVideoMJPEG(imgId, videoId, videoSrc) {
    const img = document.getElementById(imgId);
    const videoEl = document.getElementById(videoId);
    img.onload = null;
    img.onerror = null;
    img.src = '';
    img.style.display = 'none';
    // Destroy any active MSE
    if (window.mseInstances?.[videoId]) {
        destroyMSEStream(videoId);
    }
    videoEl.src = videoSrc;
    videoEl.style.display = 'block';
    videoEl.play().catch(() => {});
}

// ==================== fMP4 Stream via Media Source Extensions ====================
const MAX_BEHIND_SECS = 10;

// Check if any job is running (used to gate stream connection)
function isAnyJobRunning() {
    return (window.reconstructionState?.isRunning) ||
           (window.cdiIsRunning) ||
           (window.monoIsRunning) ||
           (window.ptychoIsRunning);
}

function connectFMP4Stream(imgId, videoId, sockPath, statusId = 'streamStatus') {
    const img = document.getElementById(imgId);
    const videoEl = document.getElementById(videoId);
    if (!videoEl) return;

    // Destroy previous MSE if exists
    if (window.mseInstances?.[videoId]) {
        destroyMSEStream(videoId);
    }

    // Hide img, show video, clear old src
    if (img) { img.style.display = 'none'; }
    videoEl.style.display = 'block';
    videoEl.pause();
    videoEl.removeAttribute('src');
    videoEl.load();

    const url = 'live.php?sock=' + encodeURIComponent(sockPath);

    const state = {
        mediaSource: null,
        sourceBuffer: null,
        reader: null,
        ready: false,
        initReceived: false,
        pendingData: [],
        segCount: 0,
        forceSeek: false,
        stuckCount: 0,
        lastLiveEdge: 0,
        lastTime: 0,
        connectTimer: null,
        monitorTimer: null,
        stopped: false,
    };
    window.mseInstances = window.mseInstances || {};
    window.mseInstances[videoId] = state;

    // Stop stream when job is no longer running
    state.monitorTimer = setInterval(() => {
        if (state.stopped) return;

        // If job ended, stop streaming
        if (!isAnyJobRunning()) {
            destroyMSEStream(videoId);
            if (img) { img.style.display = 'block'; }
            videoEl.style.display = 'none';
            return;
        }

        if (!state.sourceBuffer || !state.ready) return;
        const buf = state.sourceBuffer.buffered;
        if (buf.length === 0) { state.lastTime = videoEl.currentTime; return; }
        const liveEdge = buf.end(buf.length - 1);

        // Buffer stuck detection
        if (state.segCount > 30 && liveEdge <= state.lastLiveEdge + 0.5) {
            state.stuckCount++;
            if (state.stuckCount >= 2) {
                if (state.reader) state.reader.cancel().catch(() => {});
            }
        } else {
            state.stuckCount = 0;
        }
        state.lastLiveEdge = liveEdge;

        // If video is before buffer start, seek to buffer start
        if (videoEl.currentTime < buf.start(0) - 0.5) {
            videoEl.currentTime = buf.start(0);
        }

        // Play from the beginning: never jump forward to the live edge. The seek
        // above (:722) already pulls playback back to buffered.start(0) if it fell
        // before the buffer; appendSegment's nudge resumes play(). So we do nothing
        // here — seeking forward would skip the opening frames.
        state.lastTime = videoEl.currentTime;
    }, 2000);

    function appendSegment(data) {
        if (state.stopped) return;
        if (!state.sourceBuffer || !state.ready) {
            state.pendingData.push(data);
            return;
        }
        if (state.sourceBuffer.updating) {
            state.pendingData.push(data);
            return;
        }
        const onEnd = () => {
            state.segCount++;
            if ((state.segCount === 2 || state.forceSeek) && state.sourceBuffer.buffered.length > 0) {
                videoEl.currentTime = state.sourceBuffer.buffered.start(0);
                state.forceSeek = false;
            }
            // Video stalled at old buffer end, new data extends it — nudge to resume
            if (state.segCount > 2 && !videoEl.paused) {
                const buf = state.sourceBuffer.buffered;
                if (buf.length > 0) {
                    const liveEdge = buf.end(buf.length - 1);
                    if (liveEdge - videoEl.currentTime > 0.5) {
                        videoEl.currentTime = videoEl.currentTime;
                        videoEl.play().catch(() => {});
                    }
                }
            }
            if (state.pendingData.length > 0) {
                appendSegment(state.pendingData.shift());
            }
        };
        const onErr = (e) => {
            console.error('[SourceBuffer error]', e.error || e.message);
        };
        state.sourceBuffer.addEventListener('updateend', onEnd, { once: true });
        state.sourceBuffer.addEventListener('error', onErr, { once: true });
        try {
            state.sourceBuffer.appendBuffer(data);
        } catch (e) {
            setTimeout(() => { if (!state.stopped && state.pendingData.length > 0) appendSegment(state.pendingData.shift()); }, 100);
        }
    }

    function clearBuffer() {
        return new Promise((resolve) => {
            if (!state.sourceBuffer || state.sourceBuffer.buffered.length === 0) { resolve(); return; }
            if (state.sourceBuffer.updating) {
                state.sourceBuffer.addEventListener('updateend', () => {
                    state.sourceBuffer.addEventListener('updateend', resolve, { once: true });
                    state.sourceBuffer.remove(0, Infinity);
                }, { once: true });
            } else {
                state.sourceBuffer.addEventListener('updateend', resolve, { once: true });
                state.sourceBuffer.remove(0, Infinity);
            }
        });
    }

    function setupMediaSource() {
        if (state.mediaSource) {
            if (state.mediaSource.readyState !== 'closed') state.mediaSource.close();
        }
        state.ready = false;
        state.sourceBuffer = null;
        state.mediaSource = new MediaSource();
        videoEl.src = URL.createObjectURL(state.mediaSource);
        state.mediaSource.addEventListener('sourceopen', () => {
            const types = [
                'video/mp4;codecs="hvc1.1.6.L93.90"',
                'video/mp4;codecs="hev1.1.6.L93.90"',
                'video/mp4;codecs="avc1.640028"',
                'video/mp4;codecs="avc1.42001f"',
            ];
            let mimeType = null;
            for (const t of types) {
                if (MediaSource.isTypeSupported(t)) { mimeType = t; break; }
            }
            if (!mimeType) return;
            state.sourceBuffer = state.mediaSource.addSourceBuffer(mimeType);
            state.ready = true;
            const statusEl = document.getElementById(statusId);
            if (statusEl) statusEl.style.background = '#4caf50';
            videoEl.play().catch(() => {});
            if (state.pendingData.length > 0) appendSegment(state.pendingData.shift());
        }, { once: true });
    }

    async function connect() {
        if (state.stopped) return;
        // Only connect when job is running
        if (!isAnyJobRunning()) {
            state.connectTimer = setTimeout(connect, 2000);
            return;
        }

        try {
            const resp = await fetch(url + '&t=' + Date.now());
            if (!resp.ok) {
                state.connectTimer = setTimeout(connect, 2000);
                return;
            }
            const reader = resp.body.getReader();
            state.reader = reader;

            let buf = new Uint8Array(0);
            let pos = 0;

            const compact = () => {
                if (pos > 65536) {
                    buf = buf.slice(pos);
                    pos = 0;
                }
            };

            const ensure = async (n) => {
                while (pos + n > buf.length) {
                    compact();
                    const { done, value } = await reader.read();
                    if (done) return false;
                    const next = new Uint8Array(buf.length + value.length);
                    next.set(buf, 0);
                    next.set(value, buf.length);
                    buf = next;
                }
                return true;
            };

            // Read init segment
            if (!await ensure(4)) {
                state.connectTimer = setTimeout(connect, 2000);
                return;
            }
            let size = (buf[pos]<<24)|((buf[pos+1]&0xff)<<16)|((buf[pos+2]&0xff)<<8)|(buf[pos+3]&0xff);
            pos += 4;
            if (!await ensure(size)) {
                state.connectTimer = setTimeout(connect, 2000);
                return;
            }
            let init = buf.slice(pos, pos + size);
            pos += size;

            if (!state.initReceived) {
                setupMediaSource();
                state.pendingData.push(init);
                state.initReceived = true;
                while (!state.ready && !state.stopped) await new Promise(r => setTimeout(r, 10));
            } else {
                // Reconnect: clear old buffer, new PTS starts at 0
                state.segCount = 0;
                state.forceSeek = true;
                state.pendingData = [];
                state.stuckCount = 0;
                state.lastLiveEdge = 0;
                await clearBuffer();
            }

            // Read media segments
            let segN = 0;
            while (!state.stopped) {
                let ok;
                try { ok = await ensure(4); } catch(e) { break; }
                if (!ok) break;
                size = (buf[pos]<<24)|((buf[pos+1]&0xff)<<16)|((buf[pos+2]&0xff)<<8)|(buf[pos+3]&0xff);
                pos += 4;
                if (size <= 0 || size > 8*1024*1024) break;
                try { ok = await ensure(size); } catch(e) { break; }
                if (!ok) break;
                let frag = buf.slice(pos, pos + size);
                pos += size;

                appendSegment(frag);
                segN++;
            }
        } catch (e) {
            // connection error
        }
        if (!state.stopped) {
            state.connectTimer = setTimeout(connect, 1000);
        }
    }

    connect();
}

function destroyMSEStream(videoId) {
    const state = window.mseInstances?.[videoId];
    if (!state) return;
    state.stopped = true;
    if (state.connectTimer) clearTimeout(state.connectTimer);
    if (state.monitorTimer) clearInterval(state.monitorTimer);
    try { if (state.reader) state.reader.cancel(); } catch(e) {}
    try {
        if (state.mediaSource && state.mediaSource.readyState !== 'closed') {
            state.mediaSource.close();
        }
    } catch(e) {}
    // Revoke object URL to free memory
    const videoEl = document.getElementById(videoId);
    if (videoEl && videoEl.src?.startsWith('blob:')) {
        URL.revokeObjectURL(videoEl.src);
        videoEl.removeAttribute('src');
    }
    delete window.mseInstances[videoId];
}

// ==================== HLS Video Streaming ====================
// FIXED HLS FUNCTION - Properly destroys/recreates stream
function setupHLSStream(videoElementId, streamUrl, latencyElementId = null, statusElementId = null) {
  const video = document.getElementById(videoElementId);
  if (!video) return;

  // Clean up existing instance
  if (window.hlsInstances?.[videoElementId]) {
    window.hlsInstances[videoElementId].destroy();
    delete window.hlsInstances[videoElementId];
  }
  
  // Reset video element cleanly
  video.pause();
  video.removeAttribute('src');
  video.load();

  // Reset status indicator
  const statusEl = statusElementId ? document.getElementById(statusElementId) : null;
  if (statusEl) {
    statusEl.style.background = '#f44336';
    statusEl.style.animation = 'pulse 1.5s infinite';
  }

  // Add single cache-busting param to manifest URL only
  const separator = streamUrl.includes('?') ? '&' : '?';
  const cacheBustedUrl = `${streamUrl}${separator}_cb=${Date.now()}`;

  if (Hls.isSupported()) {
    const hls = new Hls({
      enableWorker: true,
      lowLatencyMode: false,  // More stable for local files
      backBufferLength: 90,
      maxBufferLength: 30,
      // Simple cache-busting for segments via xhrSetup
      xhrSetup: function(xhr, url) {
        const sep = url.includes('?') ? '&' : '?';
        xhr.open('GET', `${url}${sep}_cb=${Date.now()}`, true);
      }
    });
    
    hls.loadSource(cacheBustedUrl);
    hls.attachMedia(video);
    
    hls.on(Hls.Events.MANIFEST_PARSED, function() {
      if (statusEl) {
        statusEl.style.background = '#4caf50';
        statusEl.style.animation = 'none';
      }
      video.play().catch(() => {});
    });
    
    hls.on(Hls.Events.ERROR, function(event, data) {
      console.error('[HLS] Error:', data);
      if (data.fatal) {
        if (statusEl) {
          statusEl.style.background = '#f44336';
        }
        // Don't auto-destroy; let user retry
      }
    });
    
    hls.on(Hls.Events.FRAG_LOADED, function() {
      // First fragment loaded = stream is working
      if (statusEl && statusEl.style.background !== '#4caf50') {
        statusEl.style.background = '#4caf50';
        statusEl.style.animation = 'none';
      }
    });
    
    window.hlsInstances = window.hlsInstances || {};
    window.hlsInstances[videoElementId] = hls;
    
    // Latency monitor (optional)
    if (latencyElementId) {
      const latencyEl = document.getElementById(latencyElementId);
      if (latencyEl) {
        setInterval(() => {
          if (hls.liveSyncPosition && !isNaN(video.currentTime)) {
            const latency = hls.liveSyncPosition - video.currentTime;
            if (latency >= 0 && latency < 300) {  // Sanity check
              latencyEl.textContent = latency.toFixed(1);
            }
          }
        }, 1000);
      }
    }
    
  } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
    // Safari native HLS
    video.src = cacheBustedUrl;
    video.addEventListener('loadedmetadata', function onMeta() {
      video.removeEventListener('loadedmetadata', onMeta);
      if (statusEl) {
        statusEl.style.background = '#4caf50';
        statusEl.style.animation = 'none';
      }
      video.play().catch(() => {});
    }, { once: true });
  } else {
    console.error('HLS not supported in this browser');
    if (statusEl) {
      statusEl.style.background = '#999';
      statusEl.title = 'HLS not supported';
    }
  }
}

// ==================== Initialization ====================
document.addEventListener('DOMContentLoaded', function() {
    // Initialize Layui
    layui.use(['form', 'element', 'layer'], function() {
        const form = layui.form;
        const element = layui.element;
        
        form.render();
        element.init();
    });
    
    // Load path autocomplete data from images directory
    listFiles("cd " + repo + " ; find * -maxdepth 0 -type d 2>/dev/null")
        .then(data => {
            autoFillDictionary["path"] = data;
        })
        .catch(error => {
            console.error('Error loading paths:', error);
        });
    
    // Toggle floating controls
    const toggleBtn = document.getElementById('toggle-floating-btn');
    const floatingControls = document.querySelector('.floating-controls');
    const closeFloatingBtn = document.getElementById('close-floating-btn');
    
    if (toggleBtn && floatingControls) {
        toggleBtn.addEventListener('click', function() {
            if (floatingControls.style.display === 'none' || floatingControls.style.display === '') {
                floatingControls.style.display = 'flex';
                toggleBtn.innerHTML = '<i class="layui-icon layui-icon-up"></i> Hide Image Tools';
            } else {
                floatingControls.style.display = 'none';
                toggleBtn.innerHTML = '<i class="layui-icon layui-icon-down"></i> Show Image Tools';
            }
        });
    }
    
    if (closeFloatingBtn && floatingControls) {
        closeFloatingBtn.addEventListener('click', function() {
            floatingControls.style.display = 'none';
            if (toggleBtn) {
                toggleBtn.innerHTML = '<i class="layui-icon layui-icon-down"></i> Show Image Tools';
            }
        });
    }
    
    // Image transformation buttons
    const rotateBtn = document.getElementById('rotate_btn');
    const rotate180Btn = document.getElementById('rotate180_btn');
    const flipBtn = document.getElementById('flip_btn');
    const resetBtn = document.getElementById('reset_btn');
    
    if (rotateBtn) rotateBtn.addEventListener('click', () => rotateImage(90));
    if (rotate180Btn) rotate180Btn.addEventListener('click', () => transposeImage());
    if (flipBtn) flipBtn.addEventListener('click', () => flipImage());
    if (resetBtn) resetBtn.addEventListener('click', () => resetImage());
});

// ===== Section fold/expand =====
document.addEventListener('DOMContentLoaded', () => {
    const titles = [...document.querySelectorAll('.section-title')];
    if (!titles.length) return;

    function sectionChildren(t) {
        const els = [];
        let el = t.nextElementSibling;
        while (el && !el.classList.contains('section-title')) { els.push(el); el = el.nextElementSibling; }
        return els;
    }
    function setSection(t, fold) {
        sectionChildren(t).forEach((el) => {
            if (fold) {
                if (!el.hasAttribute('data-fold-display')) el.dataset.foldDisplay = el.style.display || '';
                el.style.display = 'none';
            } else {
                el.style.display = el.dataset.foldDisplay || '';
                delete el.dataset.foldDisplay;
            }
        });
    }
    function setChevron(t, folded) {
        const c = t.querySelector('.section-chevron');
        if (c) c.className = 'layui-icon section-chevron ' + (folded ? 'layui-icon-triangle-r' : 'layui-icon-triangle-d');
    }

    titles.forEach((t) => {
        const chevron = document.createElement('i');
        chevron.className = 'layui-icon layui-icon-triangle-d section-chevron';
        t.title = 'Click to fold/expand this section';
        t.addEventListener('click', () => {
            const folded = !t.classList.contains('section-collapsed');
            t.classList.toggle('section-collapsed', folded);
            setSection(t, folded);
            setChevron(t, folded);
        });
        t.appendChild(chevron);
        setSection(t, true);
        t.classList.add('section-collapsed');
        setChevron(t, true);
    });
});