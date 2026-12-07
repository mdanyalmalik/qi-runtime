// Builds the npm package's dist/: plain JavaScript (ES modules) that runs without Vite or any bundler, with its own
// copy of ONNX Runtime Web, so an application needs nothing else.
//
//   dist/index.js             the public API ('qi-runtime')
//   dist/experimental.js      engines and other low-level pieces ('qi-runtime/experimental')
//   dist/runtime.worker.js    the inference worker, which the client starts (next to index.js)
//   dist/chunk-*.js           code they share, and each ONNX Runtime build (loaded on demand)
//   dist/ort/                 ONNX Runtime's WebAssembly and its glue: our patched WebGPU builds (tools/ort/release.json,
//                             checked by SHA-256 here) and npm's plain CPU build
//   dist/types/               TypeScript declarations
//   dist/ort/manifest.json    what was copied, with sizes and hashes
//
// Everything is found relative to the module that needs it (import.meta.url), so dist/ can be served from any
// folder: as installed (a bundler copies it), copied into a site's static files, or packed into an extension.
//
//   node tools/build.mjs

import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { build } from 'rolldown';
import { findOrt } from './ort/find-ort.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dist = join(root, 'dist');
// This repository's own onnxruntime-web (installed and patched by its npm install), wherever the build is run from.
const ort = findOrt(root);
const release = JSON.parse(readFileSync(join(root, 'tools/ort/release.json'), 'utf8'));
const ortVersion = JSON.parse(readFileSync(join(ort, 'package.json'), 'utf8')).version;
if (ortVersion !== release.onnxruntimeWeb) throw new Error(`onnxruntime-web ${ortVersion} is installed; release ${release.tag} is built from ${release.onnxruntimeWeb}`);

rmSync(dist, { recursive: true, force: true });
mkdirSync(join(dist, 'ort'), { recursive: true });

// ONNX Runtime's binaries: the patched WebGPU builds must match release.json exactly (npm install puts them in
// place: tools/ort/install.mjs); the plain CPU build is npm's.
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');
const ORT_FILES = [
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.jspi.mjs',
  'ort-wasm-simd-threaded.jspi.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.wasm',
];
const manifest = { onnxruntimeWeb: ortVersion, release: release.tag, files: {} };
for (const name of ORT_FILES) {
  const bytes = readFileSync(join(ort, 'dist', name));
  const expected = release.files[name];
  if (expected && (bytes.length !== expected.size || sha256(bytes) !== expected.sha256)) {
    throw new Error(`${name} isn't release ${release.tag}'s (run npm install, which installs it: tools/ort/install.mjs)`);
  }
  writeFileSync(join(dist, 'ort', name), bytes);
  manifest.files[name] = { size: bytes.length, sha256: sha256(bytes), from: expected ? release.tag : `onnxruntime-web@${ortVersion}` };
}
writeFileSync(join(dist, 'ort', 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');

/** The source's Vite-only parts, swapped for plain JavaScript. */
const distSwaps = {
  name: 'qi-runtime-dist',
  resolveId(source, importer) {
    // Build facts: development features off (src/config/env.ts).
    if (importer && /\/config\/env$/.test(source.replace(/\.ts$/, ''))) return join(root, 'src/config/env.dist.ts');
    // ONNX Runtime's builds whose WebAssembly glue is loaded from a URL (ort-env.ts passes our glue and binary).
    const build = /^onnxruntime-web\/(webgpu|jspi|wasm)$/.exec(source);
    if (build) return join(ort, 'dist', `ort.${build[1]}.min.mjs`);
    // ort-env.ts's `?url` imports: the copies in dist/ort/, relative to the chunk that asks.
    if (source.startsWith('onnxruntime-web/') && source.endsWith('?url')) return `\0ort-url:${source.slice('onnxruntime-web/'.length, -'?url'.length)}`;
    return null;
  },
  load(id) {
    if (id.startsWith('\0ort-url:')) return `export default new URL('./ort/${id.slice('\0ort-url:'.length)}', import.meta.url).href;`;
    return null;
  },
  transform(code, id) {
    // The client starts the built worker, next to it.
    if (id.endsWith('/src/runtime/client.ts')) {
      const out = code.replace("new URL('./worker/runtime.worker.ts', import.meta.url)", "new URL('./runtime.worker.js', import.meta.url)");
      if (out === code) throw new Error('client.ts: the worker URL to rewrite was not found');
      return out;
    }
    return null;
  },
};

await build({
  input: {
    index: join(root, 'src/index.ts'),
    experimental: join(root, 'src/experimental.ts'),
    'runtime.worker': join(root, 'src/runtime/worker/runtime.worker.ts'),
  },
  platform: 'browser',
  plugins: [distSwaps],
  output: {
    dir: dist,
    format: 'esm',
    entryFileNames: '[name].js',
    chunkFileNames: 'chunk-[name]-[hash].js',
    minify: false,
    sourcemap: true,
  },
  logLevel: 'warn',
});

// Declarations, for TypeScript users (the source's own compiler settings, emitting only .d.ts).
execFileSync(join(root, 'node_modules/.bin/tsc'), ['-p', join(root, 'tsconfig.build.json')], { stdio: 'inherit' });
if (!existsSync(join(dist, 'types/index.d.ts'))) throw new Error('declarations were not written');
addDeclarationExtensions(join(dist, 'types'));

/**
 * The source imports relative modules without extensions (bundler style); declarations read under Node's ESM
 * resolution (moduleResolution node16/nodenext) need them: './x' becomes './x.js', or './x/index.js' for a folder.
 */
function addDeclarationExtensions(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      addDeclarationExtensions(path);
      continue;
    }
    if (!entry.name.endsWith('.d.ts')) continue;
    const text = readFileSync(path, 'utf8');
    const fixed = text.replace(/(from\s+|import\()(['"])(\.{1,2}\/[^'"]*?)\2/g, (match, lead, quote, spec) => {
      if (/\.(js|mjs|json)$/.test(spec)) return match;
      const target = join(dirname(path), spec);
      if (existsSync(`${target}.d.ts`)) return `${lead}${quote}${spec}.js${quote}`;
      if (existsSync(join(target, 'index.d.ts'))) return `${lead}${quote}${spec}/index.js${quote}`;
      return match;
    });
    if (fixed !== text) writeFileSync(path, fixed);
  }
}
cpSync(join(root, 'LICENSE'), join(dist, 'LICENSE'));
console.log('built', dist);
