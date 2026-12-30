import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { resolve } from 'path';
import { fileURLToPath } from 'url';

const root = fileURLToPath(new URL('.', import.meta.url));
// nginx serves the app under /CDIxx/; put the base path in the target so query strings survive the proxy.
const target = 'http://localhost/CDIxx';
const php = ['runcommand.php','api_jobs.php','api_status.php','api_run.php','live.php','log_stream.php','savefile.php','readfile.php','writefile.php','setpath.php'];
const proxy = Object.fromEntries([
  ...php.map((e) => ['/' + e, { target, changeOrigin: true }]),
  ['/images', { target, changeOrigin: true }], // result/process images for the dev preview
]);

export default defineConfig({
  base: './',
  plugins: [react()],
  build: { outDir: 'dist', rollupOptions: { input: { react: resolve(root, 'react.html') } } },
  server: { proxy },
  preview: { proxy },
});
