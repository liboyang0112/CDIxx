<?php
// writefile.php — write the request body to the path in PATH_INFO (POST writefile.php/<rel/path>).
// Used to save config files.
require_once __DIR__ . '/inc/common.php';
require_method('POST');
$rel = substr((string)($_SERVER['PATH_INFO'] ?? ''), 1); // strip leading '/'
if ($rel === '') { http_response_code(400); exit('missing path'); }
$content = (string) file_get_contents('php://input');
if (file_put_contents($rel, $content) === false) { http_response_code(500); exit('write failed'); }
echo 'saved to file: ' . $rel;
?>
