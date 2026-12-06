import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';

// The same ONNX Runtime builds the website loads (see the website's vite.config.ts).
export default defineConfig({
  resolve: {
    alias: [{ find: /^onnxruntime-web\/(webgpu|jspi|wasm)$/, replacement: resolve(import.meta.dirname, 'node_modules/onnxruntime-web/dist/ort.$1.min.mjs') }],
  },
});
