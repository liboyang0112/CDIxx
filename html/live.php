<?php
// live.php — streams fMP4 from the job's cdixx_stream.sock once it exists.
// Usage: /live.php?sock=/full/path/to/cdixx_stream.sock
//
// Readiness is push-based, not polled: server_run is signalled by the video writer at the moment
// it creates the socket, and /stream_wait blocks until then (or until the job ends). So this page
// connects once and is served the instant the stream appears — no retry loop against the filesystem.

set_time_limit(0);

// Disable all output buffering
while (ob_get_level()) ob_end_clean();
ini_set('output_buffering', '0');
ini_set('zlib.output_compression', '0');

header('Content-Type: application/octet-stream');
header('X-Accel-Buffering: no');
header('Cache-Control: no-cache');

define('CDIXX_SOCK', '/tmp/cdixx_server.sock'); // server_run unix socket

// Forward one GET to server_run over its unix socket. Returns [status, body]; status 0 = failed.
function srv_req(string $path, int $connect_timeout = 10): array {
    $fp = @stream_socket_client('unix://' . CDIXX_SOCK, $errno, $errstr, $connect_timeout);
    if (!$fp) return [0, ''];
    fwrite($fp, "GET $path HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    $resp = stream_get_contents($fp); // blocks until server_run answers and closes
    fclose($fp);
    if ($resp === false || $resp === '') return [0, ''];
    $sep = strpos($resp, "\r\n\r\n");
    $head = $sep === false ? $resp : substr($resp, 0, $sep);
    $body = $sep === false ? '' : substr($resp, $sep + 4);
    $status = 0;
    if (preg_match('#^HTTP/\S+\s+(\d+)#', $head, $m)) $status = (int)$m[1];
    return [$status, $body];
}

$sock_path = isset($_GET['sock']) ? $_GET['sock'] : '';
if (empty($sock_path)) {
    http_response_code(400);
    die("Missing sock parameter");
}

// Resolve relative to this directory
if ($sock_path[0] !== '/') {
    $sock_path = __DIR__ . '/' . $sock_path;
}

// Block until server_run reports the stream socket was created. The workdir is the socket's
// directory, canonicalized so it matches the key server_run records when the job signals ready.
$workdir = realpath(dirname($sock_path));
$ready = false;
if ($workdir !== false) {
    [$status, $body] = srv_req('/stream_wait?workdir=' . rawurlencode($workdir));
    if ($status === 200) {
        $j = json_decode($body, true);
        $ready = is_array($j) && !empty($j['ready']);
    }
}
if (!$ready) {
    http_response_code(503);
    die("Stream not available");
}

// The video writer closes any client that connects before the init segment exists
// (accept_fn: "init not ready -> close so client gets EOF and retries"). Retry until a
// connection actually yields the first (init) segment, then stream. Bounded ~60 x 300ms.
$fp = false;
$first = '';
for ($attempt = 0; $attempt < 60 && $fp === false; $attempt++) {
    $cand = @fsockopen('unix://' . $sock_path);
    if (!$cand) { usleep(300000); continue; }
    stream_set_blocking($cand, true);

    $hdr = '';
    while (strlen($hdr) < 4) {
        $c = fread($cand, 4 - strlen($hdr));
        if ($c === false || $c === '') break;
        $hdr .= $c;
    }
    if (strlen($hdr) === 4) {
        $size = unpack('N', $hdr)[1];
        if ($size > 0 && $size <= 8 * 1024 * 1024) {
            $data = '';
            while (strlen($data) < $size) {
                $chunk = fread($cand, $size - strlen($data));
                if ($chunk === false || $chunk === '') break;
                $data .= $chunk;
            }
            if (strlen($data) === $size) { $fp = $cand; $first = $hdr . $data; break; }
        }
    }
    fclose($cand);
    usleep(300000);
}
if ($fp === false) {
    http_response_code(503);
    die("Stream not available");
}

echo $first;
flush();

while (true) {
    if (connection_aborted()) break;

    // Read 4-byte BE size
    $hdr = '';
    while (strlen($hdr) < 4) {
        $c = fread($fp, 4 - strlen($hdr));
        if ($c === false || $c === '') break;
        $hdr .= $c;
    }
    if (strlen($hdr) < 4) break;

    $size = unpack('N', $hdr)[1];
    if ($size <= 0 || $size > 8 * 1024 * 1024) break;

    // Read the data
    $data = '';
    while (strlen($data) < $size) {
        $chunk = fread($fp, $size - strlen($data));
        if ($chunk === false || $chunk === '') break;
        $data .= $chunk;
    }
    if (strlen($data) < $size) break;

    echo $hdr . $data;
    flush();
}

fclose($fp);