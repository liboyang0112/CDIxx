<?php 
if ($_SERVER['REQUEST_METHOD'] === 'POST') {
  $path = file_get_contents('php://input');
  if(!file_exists($path)){
    mkdir($path);
    foreach(glob(__DIR__ . '/default/*') as $f){ copy($f, $path . '/' . basename($f)); }
    echo "create";
  }else{
    echo "exists";
  };
}
