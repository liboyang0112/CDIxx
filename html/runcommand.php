<?php 
// runcommand.php — run a shell command and return its stdout (POST body = command).
// Used by FolderPicker to list/create/delete folders (ls / mkdir+cp / rm -rf).
//
// SECURITY: raw shell_exec, runs arbitrary commands as the php-fpm user. Kept permissive
// because the UI builds folder operations from it; hardening means replacing those calls
// with dedicated validated endpoints (list / mkdir / rmdir) — a React-side change.
require_once __DIR__ . '/inc/common.php';
require_method('POST');
$cmd = (string) file_get_contents('php://input');
echo shell_exec($cmd);
?>
