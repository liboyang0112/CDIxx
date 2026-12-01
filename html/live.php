<?php
// live.php — reads fMP4 from Unix socket, serves to browser via HTTP
// Protocol from socket: [4-byte BE size][fMP4 data] repeated
// Usage: /live.php?sock=/full/path/to/cdixx_stream.sock

set_time_limit(0);

// Disable all output buffering
while (ob_get_level()) ob_end_clean();
ini_set('output_buffering', '0');
ini_set('zlib.output_compression', '0');

header('Content-Type: application/octet-stream');
header('X-Accel-Buffering: no');
header('Cache-Control: no-cache');

$sock_path = isset($_GET['sock']) ? $_GET['sock'] : '';
if (empty($sock_path)) {
    http_response_code(400);
    die("Missing sock parameter");
}

// Resolve relative to this directory
if ($sock_path[0] !== '/') {
    $sock_path = __DIR__ . '/' . $sock_path;
}

$fp = @fsockopen('unix://' . $sock_path);
if (!$fp) {
    http_response_code(503);
    die("Stream not available");
}

stream_set_blocking($fp, true);
$seg_count = 0;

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
    $seg_count++;
}

fclose($fp);
