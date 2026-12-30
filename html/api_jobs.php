<?php
// api_jobs.php — bridge: frontend <-> server_run (the recon/job server).
// Forwards job submit/cancel/status to server_run over its unix socket and passes the
// response through. React consumes:
//   POST {job, workpath[, configfile]}            -> submit a recon job
//   POST {job, args[]}                            -> submit a preprocess job
//   POST {action:"cancel", id | workdir+type}     -> cancel the active job
//   GET  ?id=N[&wait=1]                           -> status by id (long-poll with wait)
//   GET  ?workdir=&type=[&wait=1]                 -> latest status for a workdir+type
require_once __DIR__ . '/inc/common.php';
send_json_headers();

$DEFAULT_CFG = [
    'ssptycho'      => 'ssptycho.cfg',
    'ptycho'        => 'ptycho.cfg',
    'cdi'           => 'cdi.cfg',
    'multi_ptycho'  => 'multi_ptycho.cfg',
    'stripedptycho' => 'stripedptycho.cfg',
    'mono'          => 'pulse.cfg',
];

// Preprocess jobs run as tracked child processes on the server.
$PREPROCESS = ['process_ssptycho', 'process_ptycho', 'process_cdi'];

// Optional hardening: when non-empty, a recon workdir must start with one of these prefixes.
$ALLOWED_PREFIXES = []; // e.g. ['/home/boyang/SharedNTFS/']

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';

// ---------- submit / cancel (POST) ----------
if ($method === 'POST') {
    $in = json_input();

    // ---------- cancel ----------
    if (($in['action'] ?? '') === 'cancel') {
        $id = (int)($in['id'] ?? 0);
        if (!$id) {
            // Resolve the active job for workdir+type (running wins over queued).
            $w = resolve_workdir((string)($in['workdir'] ?? ''), __DIR__);
            $t = (string)($in['type'] ?? '');
            if ($w === null || $t === '') json_error(400, 'cancel needs id, or workdir+type');
            $algo = $t === 'multiptycho' ? 'multi_ptycho' : $t;
            [$st, $bd] = srv_req('/jobs');
            if ($st !== 200) json_error(502, 'cannot list jobs from recon server');
            $found = null;
            foreach (json_decode($bd, true)['jobs'] ?? [] as $j) {
                if (($j['algorithm'] ?? '') !== $algo || rtrim($j['workdir'] ?? '', '/') !== rtrim($w, '/')) continue;
                if (($j['status'] ?? '') === 'running') { $found = (int)$j['id']; break; }
                if (($j['status'] ?? '') === 'queued') $found = (int)$j['id']; // keep the last queued one
            }
            if (!$found) json_error(404, 'no active job to cancel for that workdir+type');
            $id = $found;
        }
        [$st, $bd] = srv_req('/jobs/' . $id . '/cancel', 'POST');
        if ($st === 0) json_error(502, 'recon server (' . CDIXX_SOCK . ') not running');
        http_response_code($st);
        echo $bd;
        exit;
    }

    if (empty($in['job'])) {
        json_error(400, 'need "job" (recon: workpath+configfile; preprocess: args array)');
    }
    $job = (string)$in['job'];

    // ---------- preprocess: run an html/ script as a tracked server child job ----------
    if (in_array($job, $PREPROCESS, true)) {
        $args = $in['args'] ?? null;
        if (!is_array($args) || count($args) === 0) json_error(400, "preprocess job needs non-empty 'args' array");
        if (count($args) > 16) json_error(400, 'too many args');
        foreach ($args as $a) {
            if (!is_string($a) || !preg_match('/^[\w.\/-]+$/', $a)) json_error(400, 'invalid preprocess arg (allowed: letters, digits, . - _ /)');
        }
        [$status, $body] = srv_req('/jobs', 'POST', json_encode(['job' => $job, 'args' => array_values($args)], JSON_UNESCAPED_SLASHES));
        if ($status === 0) json_error(502, 'recon server (' . CDIXX_SOCK . ') not running');
        http_response_code($status);
        echo $body;
        exit;
    }

    // ---------- recon submit ----------
    if (empty($in['workpath'])) json_error(400, 'need "workpath" for recon jobs');
    $workdir = resolve_workdir((string)$in['workpath'], __DIR__);
    if ($workdir === null) json_error(400, 'invalid workpath');
    if ($ALLOWED_PREFIXES) {
        $ok = false;
        foreach ($ALLOWED_PREFIXES as $p) if (str_starts_with($workdir, $p)) $ok = true;
        if (!$ok) json_error(403, 'workpath not allowed');
    }
    $cfg = $in['configfile'] ?? ($DEFAULT_CFG[$job] ?? null);
    if (!$cfg) json_error(400, "no configfile for job '$job'");

    @unlink($workdir . '/cdixx_stream.sock'); // stale socket from a dead run would degrade streaming to file-only
    [$status, $body] = srv_req('/jobs', 'POST', json_encode([
        'job' => $job, 'workpath' => $workdir, 'configfile' => $cfg,
    ], JSON_UNESCAPED_SLASHES));
    if ($status === 0) json_error(502, 'recon server (' . CDIXX_SOCK . ') not running');
    http_response_code($status);
    echo $body;
    exit;
}

// ---------- status by id (GET ?id=N[&wait=1]) ----------
if (($id = $_GET['id'] ?? '') !== '') {
    $jid = intval($id);
    // wait=1 -> long-poll: server_run holds until the job's state changes (notify-driven).
    [$status, $body] = srv_req('/jobs/' . $jid . (!empty($_GET['wait']) ? '/wait' : ''));
    if ($status === 0) json_error(502, 'recon server (' . CDIXX_SOCK . ') not running');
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

// ---------- status by workdir+type (GET ?workdir=&type=[&wait=1]) ----------
$workdir = resolve_workdir((string)($_GET['workdir'] ?? ''), __DIR__);
$type    = (string)($_GET['type'] ?? '');
if ($workdir === null || $type === '') json_error(400, 'need id, or workdir+type');
$algo = $type === 'multiptycho' ? 'multi_ptycho' : $type;

[$status, $body] = srv_req('/jobs');
if ($status !== 200) json_error(502, 'cannot list jobs from recon server');
$jobs = json_decode($body, true)['jobs'] ?? [];

$latest = null;
foreach ($jobs as $j) { // list is id-ordered; last match wins
    if (($j['algorithm'] ?? '') === $algo && rtrim($j['workdir'] ?? '', '/') === rtrim($workdir, '/')) $latest = $j;
}
if (!$latest) {
    json_out(['running' => false, 'id' => null, 'status' => 'none', 'log' => '']);
}

// wait=1 -> long-poll until the job's state changes.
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
json_out([
    'running'   => in_array($job['status'] ?? '', ['queued', 'running'], true),
    'id'        => $job['id'],
    'status'    => $job['status'],
    'exitCode'  => $job['exitCode'],
    'durationS' => $job['durationS'],
    'log'       => $logContent,
]);