<?php 
// setpath.php — ensure a working folder exists; if missing, create it and seed with the
// default/ templates. POST body = path. Returns "create" or "exists".
require_once __DIR__ . '/inc/common.php';
require_method('POST');
$path = (string) file_get_contents('php://input');
if ($path === '') { http_response_code(400); exit('missing path'); }
if (!file_exists($path)) {
    if (!mkdir($path) && !is_dir($path)) { http_response_code(500); exit('create failed'); }
    foreach (glob(__DIR__ . '/default/*') ?: [] as $f) { copy($f, $path . '/' . basename($f)); }
    echo 'create';
} else {
    echo 'exists';
}
