// `npm install` in this repo (the `prepare` script): patch and replace the onnxruntime-web that the tests use (a dev dependency here). When
// qi-runtime is installed as a dependency, the project that installs it runs tools/patch-ort.mjs and tools/ort/install.mjs
// itself (onnxruntime-web is a peer dependency), so this does nothing inside node_modules.

import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
if (!root.split(/[\\/]/).includes('node_modules')) {
  for (const script of ['tools/patch-ort.mjs', 'tools/ort/install.mjs']) {
    execFileSync(process.execPath, [join(root, script), root], { stdio: 'inherit' });
  }
}
