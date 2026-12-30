<?php
// readfile.php — return a file's contents (POST body = path). Used to load config files.
require_once __DIR__ . '/inc/common.php';
require_method('POST');
$path = (string) file_get_contents('php://input');
if ($path === '' || !is_file($path)) { http_response_code(404); exit('not found'); }
echo file_get_contents($path);
?>
