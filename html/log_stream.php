<?php
// log_stream.php — real-time job log.
// Tails <workdir>/job_<id>_<algo>.log and pushes new bytes as the job writes them, until the job
// reaches a terminal state. The frontend reads this with fetch().body.getReader() and appends live.
// Same streaming pattern as live.php (X-Accel-Buffering: no + periodic flush); no nginx/php config change.
header('Content-Type: text/plain; charset=utf-8');
header('Cache-Control: no-cache, no-store, must-revalidate');
header('X-Accel-Buffering: no'); // nginx: stream straight through, don't buffer

@ini_set('max_execution_time', 0);   // a job can run for minutes; don't time out the request
while (ob_get_level()) ob_end_clean(); // close any active OB layer so flush() streams live (ini_set alone won't)
@ini_set('output_buffering', 'off'); // flush per chunk, never hold the whole response
@ini_set('zlib.output_compression', '0'); // compression would buffer the stream

define('CDIXX_SOCK', '/tmp/cdixx_server.sock');

// Forward one request to server_run over its unix socket. Returns [status, body]; status 0 = failed.
function srv_req(string $path): array {
    $fp = @stream_socket_client('unix://' . CDIXX_SOCK, $errno, $errstr, 10);
    if (!$fp) return [0, ''];
    fwrite($fp, "GET $path HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    $resp = stream_get_contents($fp);
    fclose($fp);
    if ($resp === false || $resp === '') return [0, ''];
    $sep = strpos($resp, "\r\n\r\n");
    $head = $sep === false ? $resp : substr($resp, 0, $sep);
    $body = $sep === false ? '' : substr($resp, $sep + 4);
    $status = 0;
    if (preg_match('#^HTTP/\S+\s+(\d+)#', $head, $m)) $status = (int)$m[1];
    return [$status, $body];
}

$workdir = $_GET['workdir'] ?? '';
$type    = $_GET['type'] ?? '';
if (!$workdir || !$type) { http_response_code(400); exit('need workdir+type'); }
if (!preg_match('/^[\w.\-\/]+$/', $workdir)) { http_response_code(400); exit('invalid workdir'); }
if ($workdir[0] !== '/') $workdir = __DIR__ . '/' . $workdir; // repo-relative from the page
$workdir = realpath($workdir) ?: $workdir;                     // match the server's canonicalized workdir
$algo = $type === 'multiptycho' ? 'multi_ptycho' : $type;

// Resolve the latest job for this workdir+type (same matching as api_jobs.php).
[$status, $body] = srv_req('/jobs');
if ($status !== 200) { http_response_code(502); exit('recon server not running'); }
$latest = null;
foreach (json_decode($body, true)['jobs'] ?? [] as $j) {
    if (($j['algorithm'] ?? '') === $algo && rtrim($j['workdir'] ?? '', '/') === rtrim($workdir, '/')) $latest = $j;
}
if (!$latest) exit; // no matching job yet — close quietly; the frontend re-checks status

$logPath = (string)($latest['log'] ?? '');
$id      = (int)$latest['id'];
$offset  = 0;

// Drain any unread bytes from $logPath starting at $offset; returns true if something was sent.
$drain = function () use ($logPath, &$offset): bool {
    if ($logPath === '') return false;
    clearstatcache(true, $logPath); // PHP caches stat per request — without this the log's growth is invisible
    if (!is_file($logPath)) return false;
    $size = filesize($logPath);
    if ($size <= $offset) return false;
    $fp = @fopen($logPath, 'rb');
    if (!$fp) return false;
    fseek($fp, $offset);
    while (!feof($fp) && !connection_aborted()) {
        $chunk = fread($fp, 8192);
        if ($chunk === false || $chunk === '') break;
        echo $chunk;
        flush();
        $offset += strlen($chunk);
    }
    fclose($fp);
    return true;
};

// Pure delivery: tail the log until the viewer goes away. We never consult job state here —
// completion is the frontend's concern (its wait=1 long-poll), and it stops us by disconnecting.
while (true) {
    if (connection_aborted()) break;          // frontend stopped us when the job finished
    $drain();                                  // push whatever is new right now
    usleep(150 * 1000);                        // ~150ms cadence: responsive, negligible load
}