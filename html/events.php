<?php
// events.php — Server-Sent Events: push job completion to the browser instead of polling.
//   ?workdir=&type=  -> emits a ReconStatus JSON (same shape as api_jobs status-by-workdir)
//   ?id=N            -> emits a Job JSON with logContent (same shape as api_jobs ?id=)
// Chains server_run's notify-driven /jobs/<id>/wait (returns on a state change or the 5s cap),
// emitting once the job is terminal and then closing. The browser holds ONE EventSource
// connection — no polling intervals; completion arrives the instant it happens.
require_once __DIR__ . '/inc/common.php';

header('Content-Type: text/event-stream');
header('Cache-Control: no-cache');
header('Connection: keep-alive');
header('X-Accel-Buffering: no'); // nginx: stream straight through, don't buffer
while (ob_get_level()) ob_end_clean();
@ini_set('output_buffering', 'off');
@ini_set('zlib.output_compression', '0');
@ini_set('max_execution_time', 0);

$id      = isset($_GET['id']) ? (int)$_GET['id'] : 0;
$workdir = resolve_workdir((string)($_GET['workdir'] ?? ''), __DIR__);
$type    = (string)($_GET['type'] ?? '');

// Resolve which job to watch.
if ($id > 0) {
    $jobId = $id;
} else {
    if ($workdir === null || $type === '') { http_response_code(400); exit('need id, or workdir+type'); }
    $algo = $type === 'multiptycho' ? 'multi_ptycho' : $type;
    [$st, $bd] = srv_req('/jobs');
    if ($st !== 200) { http_response_code(502); exit('recon server not running'); }
    $latest = null;
    foreach (json_decode($bd, true)['jobs'] ?? [] as $j) {
        if (($j['algorithm'] ?? '') === $algo && rtrim($j['workdir'] ?? '', '/') === rtrim($workdir, '/')) $latest = $j;
    }
    if (!$latest) { http_response_code(404); exit('no job for that workdir+type'); }
    $jobId = (int)$latest['id'];
}

$terminal = fn(array $j): bool => in_array($j['status'] ?? '', ['done', 'failed', 'cancelled'], true);
$logOf = static function (array $j): string {
    $p = (string)($j['log'] ?? '');
    return ($p !== '' && is_file($p)) ? (string)@file_get_contents($p) : '';
};

// Hold the connection, re-arming /wait until the job reaches a terminal state.
while (!connection_aborted()) {
    echo ": ping\n\n"; flush();                              // keep-alive heartbeat (SSE comment; client ignores it)
    [$st, $bd] = srv_req('/jobs/' . $jobId . '/wait');       // blocks until terminal or the 5s cap
    if ($st !== 200) break;                                  // server gone — close; EventSource will reconnect
    $j = json_decode($bd, true);
    if (!is_array($j)) break;
    if ($terminal($j)) {
        $payload = $id > 0
            ? ['id' => $j['id'], 'status' => $j['status'] ?? '', 'logContent' => $logOf($j)]
            : ['running' => false, 'id' => $j['id'], 'status' => $j['status'] ?? '',
               'exitCode' => $j['exitCode'] ?? null, 'durationS' => $j['durationS'] ?? null, 'log' => $logOf($j)];
        echo 'data: ' . json_encode($payload) . "\n\n";
        flush();
        break; // terminal — done
    }
    // not terminal (5s cap elapsed, still running): loop and re-arm /wait
}