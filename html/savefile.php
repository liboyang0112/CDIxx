<?php 
// savefile.php — multipart upload of one or more files into a directory.
// Fields: path (target dir), files[] (uploaded files). Used for dataset/image uploads.
require_once __DIR__ . '/inc/common.php';
require_method('POST');
$path = (string)($_POST['path'] ?? '');
if ($path === '' || !isset($_FILES['files'])) { http_response_code(400); exit('missing path or files'); }
$names = $_FILES['files']['name'];
$tmps  = $_FILES['files']['tmp_name'];
if (!is_array($names)) { $names = [$names]; $tmps = [$tmps]; }
for ($i = 0, $n = count($names); $i < $n; $i++) {
    $name = basename((string)$names[$i]);          // strip any directory component
    move_uploaded_file($tmps[$i], rtrim($path, '/') . '/' . $name);
}
echo 'ok';
