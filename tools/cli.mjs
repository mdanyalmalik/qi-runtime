#!/usr/bin/env node
// qi-runtime's command line.
//
//   npx qi-runtime copy-assets <folder>   copies the built runtime (dist/: modules, worker, ONNX Runtime files) into a
//                                         folder a site or extension serves, e.g. public/qi-runtime; the page then
//                                         imports <folder>/index.js, or passes workerUrl if it bundles the client.
//   npx qi-runtime setup-ort [project]     for applications using the TypeScript source: patches the project's
//                                         onnxruntime-web and installs the runtime's ONNX Runtime build over it
//                                         (downloaded from GitHub once, checked by SHA-256, cached in ~/.cache/quick-inf).
//                                         Run it from the project's postinstall. The built package doesn't need it.

import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const dist = resolve(dirname(fileURLToPath(import.meta.url)), '../dist');
const [command, target] = process.argv.slice(2);

if (command === 'copy-assets' && target) {
  if (!existsSync(join(dist, 'runtime.worker.js'))) {
    console.error('qi-runtime: dist/ is missing (a source checkout: run `npm run build` first)');
    process.exit(1);
  }
  const out = resolve(target);
  mkdirSync(out, { recursive: true });
  cpSync(dist, out, { recursive: true, filter: (src) => !src.includes(`${join(dist, 'types')}`) && !src.endsWith('.map') });
  console.log(`qi-runtime: copied the runtime to ${out}`);
} else if (command === 'setup-ort') {
  const project = resolve(target ?? process.env.INIT_CWD ?? process.cwd());
  const tools = resolve(dirname(fileURLToPath(import.meta.url)));
  for (const script of ['patch-ort.mjs', 'ort/install.mjs']) execFileSync(process.execPath, [join(tools, script), project], { stdio: 'inherit' });
} else {
  console.error('usage: qi-runtime copy-assets <folder> | setup-ort [project folder]');
  process.exit(2);
}
