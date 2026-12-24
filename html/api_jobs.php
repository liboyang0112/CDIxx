<?php
// api_jobs.php — bridge: frontend JS <-> server_run (localhost recon service).
// nginx untouched: php-fpm serves this file as usual; it only forwards HTTP to 127.0.0.1:30000.
//
// POST {"job":"ssptycho","workpath":"/abs/dir","configfile":"x.cfg"(optional)} -> server_run /jobs -> 202 + job JSON (id)
// POST {"action":"cancel","workdir":...,"type":...} or {"action":"cancel","id":N} -> terminate the active job
// GET  ?workdir=/abs/dir&type=ssptycho   -> latest job status for that workdir+type, with log contents
//        (same query shape + {running,log} fields the existing poller in main.js already consumes)
// GET  ?id=N                             -> direct job status from server_run
header('Content-Type: application/json');
header('Cache-Control: no-cache, no-store, must-revalidate');

define('CDIXX_SOCK', '/tmp/cdixx_server.sock'); // server_run unix socket
// Optional hardening: if non-empty, workdir must start with one of these prefixes.
$ALLOWED_PREFIXES = []; // e.g. ['/home/boyang/SharedNTFS/']

$DEFAULT_CFG = [
    'ssptycho'      => 'ssptycho.cfg',
    'ptycho'        => 'ptycho.cfg',
    'cdi'           => 'cdi.cfg',
    'multi_ptycho'  => 'multi_ptycho.cfg',
    'stripedptycho' => 'stripedptycho.cfg',
    'mono'          => 'pulse.cfg',
];

// Preprocess jobs: html/ scripts run as tracked child processes on the server.
$PREPROCESS = ['process_ssptycho', 'process_ptycho', 'process_cdi'];

// Forward one HTTP request to server_run via raw socket (no curl / allow_url_fopen dependency).
// $path like '/jobs' or '/jobs/3'. Returns [status, body]; status 0 = connection failed.
function srv_req(string $path, string $method = 'GET', ?string $body = null): array {
    $fp = @stream_socket_client( 'unix://' . CDIXX_SOCK, $errno, $errstr, 10);
    if (!$fp) return [0, ''];
    $req = "$method $path HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
    if ($body !== null) {
        $req .= "Content-Type: application/json\r\nContent-Length: " . strlen($body) . "\r\n";
    }
    $req .= "\r\n" . ($body ?? '');
    fwrite($fp, $req);
    $resp = stream_get_contents($fp);
    fclose($fp);
    if ($resp === false || $resp === '') return [0, ''];
    $sep = strpos($resp, "\r\n\r\n");
    $head = $sep === false ? $resp : substr($resp, 0, $sep);
    $bbody = $sep === false ? '' : substr($resp, $sep + 4);
    $status = 0;
    if (preg_match('#^HTTP/\S+\s+(\d+)#', $head, $m)) $status = (int)$m[1];
    return [$status, $bbody];
}

function fail(int $code, string $msg): never {
    http_response_code($code);
    echo json_encode(['error' => $msg]);
    exit;
}

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

// ---------- submit ----------
if ($method === 'POST') {
    $in = json_decode(file_get_contents('php://input'), true);

    // ---------- cancel ----------
    if (($in['action'] ?? '') === 'cancel') {
        $id = (int)($in['id'] ?? 0);
        if (!$id) {
            // resolve the active job for workdir+type (running wins over queued)
            $w = (string)($in['workdir'] ?? '');
            $t = (string)($in['type'] ?? '');
            if ($w === '' || !$t) fail(400, 'cancel needs id, or workdir+type');
            if (!preg_match('/^[\w.\-\/]+$/', $w)) fail(400, 'invalid workdir');
            if ($w[0] !== '/') $w = __DIR__ . '/' . $w; // repo-relative from the page
            $w = realpath($w) ?: $w; // match server's canonicalized workdir
            $algo = $t === 'multiptycho' ? 'multi_ptycho' : $t;
            [$st, $bd] = srv_req('/jobs');
            if ($st !== 200) fail(502, 'cannot list jobs from recon server');
            $found = null;
            foreach (json_decode($bd, true)['jobs'] ?? [] as $j) {
                if (($j['algorithm'] ?? '') !== $algo || rtrim($j['workdir'] ?? '', '/') !== rtrim($w, '/')) continue;
                if (($j['status'] ?? '') === 'running') { $found = (int)$j['id']; break; }
                if (($j['status'] ?? '') === 'queued') $found = (int)$j['id']; // keep the last queued one
            }
            if (!$found) fail(404, 'no active job to cancel for that workdir+type');
            $id = $found;
        }
        [$st, $bd] = srv_req('/jobs/' . $id . '/cancel', 'POST');
        if ($st === 0) fail(502, "recon server (" . CDIXX_SOCK . ") not running");
        http_response_code($st);
        echo $bd;
        exit;
    }

    if (!$in || empty($in['job'])) {
        fail(400, 'need "job" (recon: workpath+configfile; preprocess: args array)');
    }
    $job = (string)$in['job'];

    // ---------- preprocess: run an html/ script as a tracked server child job ----------
    if (in_array($job, $PREPROCESS, true)) {
        $args = $in['args'] ?? null;
        if (!is_array($args) || count($args) === 0) fail(400, "preprocess job needs non-empty 'args' array");
        if (count($args) > 16) fail(400, 'too many args');
        foreach ($args as $a) {
            if (!is_string($a) || !preg_match('/^[\w.\/-]+$/', $a)) fail(400, 'invalid preprocess arg (allowed: letters, digits, . - _ /)');
        }
        [$status, $body] = srv_req('/jobs', 'POST', json_encode(['job' => $job, 'args' => array_values($args)], JSON_UNESCAPED_SLASHES));
        if ($status === 0) fail(502, "recon server (" . CDIXX_SOCK . ") not running");
        http_response_code($status);
        echo $body;
        exit;
    }

    if (empty($in['workpath'])) {
        fail(400, 'need "workpath" for recon jobs');
    }
    $workdir = (string)$in['workpath'];
    if ($workdir !== '' && $workdir[0] !== '/') $workdir = __DIR__ . '/' . $workdir; // JS sends repo-relative paths
    if (!preg_match('/^[\w.\-\/]+$/', $workdir)) fail(400, 'invalid workpath');
    $workdir = realpath($workdir) ?: $workdir; // resolve symlinks so it matches the server's canonical workdir
    if ($ALLOWED_PREFIXES) {
        $ok = false;
        foreach ($ALLOWED_PREFIXES as $p) if (str_starts_with($workdir, $p)) $ok = true;
        if (!$ok) fail(403, 'workpath not allowed');
    }
    $cfg = $in['configfile'] ?? ($DEFAULT_CFG[$job] ?? null);
    if (!$cfg) fail(400, "no configfile for job '$job'");

    @unlink($workdir . '/cdixx_stream.sock'); // stale socket from a dead run would degrade streaming to file-only
    [$status, $body] = srv_req('/jobs', 'POST', json_encode([
        'job' => $job, 'workpath' => $workdir, 'configfile' => $cfg,
    ], JSON_UNESCAPED_SLASHES));
    if ($status === 0) fail(502, "recon server (" . CDIXX_SOCK . ") not running");
    http_response_code($status);
    echo $body;
    exit;
}

// ---------- status by id ----------
if (($id = $_GET['id'] ?? '') !== '') {
    $jid = intval($id);
    // wait=1 -> long-poll: recon server holds until the job's state changes (notify-driven)
    [$status, $body] = srv_req('/jobs/' . $jid . (!empty($_GET['wait']) ? '/wait' : ''));
    if ($status === 0) fail(502, "recon server (" . CDIXX_SOCK . ") not running");
    http_response_code($status);
    $j = json_decode($body, true);
    if (is_array($j) && !empty($j['log']) && is_file($j['log'])) {
        $j['logContent'] = (string)@file_get_contents($j['log']); // preprocess pages display job output
        echo json_encode($j);
    } else {
        echo $body;
    }
    exit;
}

// ---------- status by workdir+type (old api_status.php shape + extras) ----------
$workdir = $_GET['workdir'] ?? '';
$type    = $_GET['type'] ?? '';
if (!$workdir || !$type) fail(400, 'need id, or workdir+type');
if (!preg_match('/^[\w.\-\/]+$/', $workdir)) fail(400, 'invalid workdir');
if ($workdir[0] !== '/') $workdir = __DIR__ . '/' . $workdir; // repo-relative from the page
$workdir = realpath($workdir) ?: $workdir; // match server's canonicalized workdir
$algo = $type === 'multiptycho' ? 'multi_ptycho' : $type;

[$status, $body] = srv_req('/jobs');
if ($status !== 200) fail(502, 'cannot list jobs from recon server');
$jobs = json_decode($body, true)['jobs'] ?? [];

$latest = null;
foreach ($jobs as $j) { // list is id-ordered; last match wins
    if (($j['algorithm'] ?? '') === $algo && rtrim($j['workdir'] ?? '', '/') === rtrim($workdir, '/')) {
        $latest = $j;
    }
}
if (!$latest) {
    echo json_encode(['running' => false, 'id' => null, 'status' => 'none', 'log' => '']);
    exit;
}

// wait=1 -> long-poll: recon server holds this request until the job's state changes (notify-driven)
$job = $latest;
if (!empty($_GET['wait'])) {
    [$wst, $wbody] = srv_req('/jobs/' . intval($latest['id']) . '/wait');
    if ($wst === 200) {
        $decoded = json_decode($wbody, true);
        if (is_array($decoded)) $job = $decoded;
    }
}

$logContent = '';
if (!empty($job['log']) && is_file($job['log'])) {
    $logContent = (string)@file_get_contents($job['log']);
}
echo json_encode([
    'running'    => in_array($job['status'] ?? '', ['queued', 'running'], true),
    'id'         => $job['id'],
    'status'     => $job['status'],
    'exitCode'   => $job['exitCode'],
    'durationS'  => $job['durationS'],
    'log'        => $logContent,
]);