<?php
// html/inc/common.php — shared bootstrap for the CDIxx PHP endpoints.
// Included by each endpoint; defines config, response/input helpers, path resolution,
// and the server_run unix-socket HTTP client. Produces no output on its own.

// server_run unix socket (the recon/job server). php-fpm connects over unix://.
define('CDIXX_SOCK', '/tmp/cdixx_server.sock');

// ---- response helpers --------------------------------------------------------

// Standard no-cache JSON headers for API endpoints.
function send_json_headers(): void {
    header('Content-Type: application/json');
    header('Cache-Control: no-cache, no-store, must-revalidate');
}

// Emit a JSON body with the given status and terminate.
function json_out(mixed $data, int $code = 200): never {
    send_json_headers();
    http_response_code($code);
    echo json_encode($data);
    exit;
}

// Emit a JSON error envelope {"error": msg} with the given status and terminate.
function json_error(int $code, string $msg): never {
    json_out(['error' => $msg], $code);
}

// ---- request helpers ---------------------------------------------------------

// Terminate with 405 unless the request uses the given method.
function require_method(string $method): void {
    if (($_SERVER['REQUEST_METHOD'] ?? '') !== $method) {
        json_error(405, 'Method not allowed');
    }
}

// Decode the JSON request body into an array (empty array if absent or invalid).
function json_input(): array {
    $in = json_decode(file_get_contents('php://input'), true);
    return is_array($in) ? $in : [];
}

// ---- path helpers ------------------------------------------------------------

// Validate + canonicalize a workdir sent by the page. Repo-relative paths resolve
// against $base (the html root) so they match server_run's canonicalized workdir.
// Returns null when empty or when it fails the allowed-character check.
function resolve_workdir(string $w, string $base): ?string {
    if ($w === '' || !preg_match('/^[\w.\-\/]+$/', $w)) return null;
    if ($w[0] !== '/') $w = $base . '/' . $w;
    $r = realpath($w);
    return $r !== false ? $r : $w;
}

// ---- server_run client --------------------------------------------------------

// Forward one HTTP request to server_run over its unix socket (no curl / allow_url_fopen).
// $path like '/jobs' or '/jobs/3'. Returns [status, body]; status 0 = connection failed.
function srv_req_once(string $path, string $method = 'GET', ?string $body = null, int $timeout = 10): array {
    $fp = @stream_socket_client('unix://' . CDIXX_SOCK, $errno, $errstr, $timeout);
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
    $status = 0;
    if (preg_match('#^HTTP/\S+\s+(\d+)#', $head, $m)) $status = (int) $m[1];
    return [$status, $sep === false ? '' : substr($resp, $sep + 4)];
}

// Bring server_run back up when it is down: run start_server.sh (repo root), which clears
// the stale socket, relaunches server_run detached, and waits until it is ready. At most one
// attempt per request; the script's flock + server_run's single-instance guard prevent storms.
function ensure_server_running(): void {
    static $attempted = false;
    if ($attempted) return;
    $attempted = true;
    $script = dirname(dirname(__DIR__)) . '/start_server.sh'; // html/inc -> repo root
    if (!is_file($script)) return;
    @exec(escapeshellarg($script) . ' >/dev/null 2>&1');       // blocks until ready or ~30s timeout
}

// srv_req with automatic recovery: on a failed connection (server down), try to (re)start
// server_run once, then retry the request. Same [status, body] contract as before.
function srv_req(string $path, string $method = 'GET', ?string $body = null, int $timeout = 10): array {
    [$status, $resp] = srv_req_once($path, $method, $body, $timeout);
    if ($status === 0) {                 // server unreachable -> restart it, then retry once
        ensure_server_running();
        [$status, $resp] = srv_req_once($path, $method, $body, $timeout);
    }
    return [$status, $resp];
}