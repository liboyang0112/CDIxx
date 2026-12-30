import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'path';
import { fileURLToPath } from 'url';

const root = fileURLToPath(new URL('.', import.meta.url));
const php = ['runcommand.php','api_jobs.php','api_status.php','api_run.php','live.php','log_stream.php','savefile.php','readfile.php','writefile.php','setpath.php'];
const proxy = Object.fromEntries(php.map((e) => ['/' + e, { target: 'http://localhost', changeOrigin: true, rewrite: () => '/CDIxx/' + e }]));

export default defineConfig({
  base: './',
  plugins: [react()],
  build: { outDir: 'dist', rollupOptions: { input: { index: resolve(root, 'index.html') } } },
  server: { proxy },
  preview: { proxy },
});
