// Builds a workspace for a check-validation app: runtime/ → this checkout, app/serve/ = the app + dist/ as qi/.
import { cpSync, mkdirSync, rmSync, symlinkSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '../..');
const [task, workspace] = process.argv.slice(2);
rmSync(workspace, { recursive: true, force: true });
mkdirSync(join(workspace, 'app/serve'), { recursive: true });
symlinkSync(root, join(workspace, 'runtime'));
cpSync(join(here, task), join(workspace, 'app/serve'), { recursive: true });
cpSync(join(root, 'dist'), join(workspace, 'app/serve/qi'), { recursive: true, filter: (p) => !p.includes('/types') && !p.endsWith('.map') });
console.log('workspace', workspace);
