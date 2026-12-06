// Where the project's onnxruntime-web package is installed: the first node_modules/onnxruntime-web above the project
// directory (`from`, else the command-line argument, else npm's INIT_CWD, else the current directory). qi-runtime has onnxruntime-web
// as a peer dependency, so the project that installs qi-runtime installs it too, and these scripts patch that copy.

import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';

export function findOrt(from) {
  let dir = resolve(from ?? process.argv[2] ?? process.env.INIT_CWD ?? process.cwd());
  for (;;) {
    const candidate = join(dir, 'node_modules', 'onnxruntime-web');
    if (existsSync(join(candidate, 'package.json'))) return candidate;
    const parent = dirname(dir);
    if (parent === dir) throw new Error('onnxruntime-web is not installed (it is a peer dependency of qi-runtime)');
    dir = parent;
  }
}
