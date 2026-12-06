// Vite settings for applications that import qi-runtime's TypeScript source (`qi-runtime/runtime/client`, …):
//
//   import { qiRuntime } from 'qi-runtime/vite';
//   export default defineConfig({ plugins: [qiRuntime()] });
//
// It does what such an application otherwise writes by hand: serves qi-runtime as source (not pre-bundled: its
// worker is found with new URL(…, import.meta.url)), uses one copy of onnxruntime-web (the application's, which
// `qi-runtime setup-ort` patches) even when qi-runtime is linked from elsewhere, picks ONNX Runtime's builds that load
// their WebAssembly glue from a URL (src/runtime/onnx/ort-env.ts passes the runtime's own glue and binary), builds
// workers as ES modules, and lets the dev server read a linked qi-runtime checkout.
//
// Applications that use the built package (`import … from 'qi-runtime'`) don't need this plugin.

import { existsSync, realpathSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';

/** @param {{ root?: string }} [options] root: the application's folder (default: Vite's root). */
export function qiRuntime(options = {}) {
  return {
    name: 'qi-runtime',
    config(config) {
      const root = resolve(options.root ?? config.root ?? process.cwd());
      const ort = findUp(root, 'node_modules/onnxruntime-web');
      if (!ort) throw new Error('qi-runtime/vite: onnxruntime-web is not installed (npm install onnxruntime-web@1.30.0)');
      const runtime = findUp(root, 'node_modules/qi-runtime');
      return {
        worker: { format: 'es' },
        resolve: {
          dedupe: ['onnxruntime-web'],
          alias: [{ find: /^onnxruntime-web\/(webgpu|jspi|wasm)$/, replacement: join(ort, 'dist/ort.$1.min.mjs') }],
        },
        optimizeDeps: { exclude: ['qi-runtime'] },
        server: { fs: { allow: [root, ...(runtime ? [realpathSync(runtime)] : [])] } },
      };
    },
  };
}

function findUp(from, path) {
  for (let dir = from; ; dir = dirname(dir)) {
    if (existsSync(join(dir, path))) return join(dir, path);
    if (dirname(dir) === dir) return null;
  }
}
