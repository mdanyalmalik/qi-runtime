// Verification: application data stays the application's, and runtimes with different storage stay apart.
//
// 1. An app keeps notes in its own store inside the runtime's database (defineDatabase) and in a database of its own.
//    Loading, unloading and deleting a model, and a restart of the store, leave both untouched, and the runtime's
//    database holds only the runtime's stores plus the app's.
// 2. Runtime A (database a, folder a) saves a model; runtime B (database b, folder b) starts on the same origin (its
//    store removes files it doesn't know, in its folder only); runtime A loads again without downloading.
//
//   node eval/verify/isolation.mjs      (after npm run build)

import { cpSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startHfMirror } from '../../tools/browser/hf-mirror.mjs';
import { serveFolder } from '../../tools/browser/static-server.mjs';
import { launchChrome, waitFor } from '../../tools/browser/chrome.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const site = mkdtempSync(join(tmpdir(), 'qi-iso-'));
cpSync(join(root, 'dist'), join(site, 'qi'), { recursive: true, filter: (p) => !p.includes('/types') && !p.endsWith('.map') });
writeFileSync(
  join(site, 'index.html'),
  `<!doctype html><meta charset="utf-8"><script type="module">
import { RuntimeClient, defineDatabase } from './qi/index.js';
const which = new URLSearchParams(location.search).get('runtime') ?? 'a';
const client = new RuntimeClient({ database: 'db-' + which, modelsFolder: 'models-' + which });
const shared = defineDatabase(() => 'db-' + which, [{ name: 'notes', keyPath: 'id' }]);
const own = defineDatabase(() => 'app-own', [{ name: 'notes', keyPath: 'id' }]);
window.iso = {
  client,
  writeNotes: () => Promise.all([shared.put('notes', { id: 1, text: 'shared' }), own.put('notes', { id: 1, text: 'own' })]),
  readNotes: async () => [(await shared.get('notes', 1))?.text, (await own.get('notes', 1))?.text],
  stores: () => new Promise((res) => { const r = indexedDB.open('db-' + which); r.onsuccess = () => { res([...r.result.objectStoreNames].sort()); r.result.close(); }; }),
  folders: async () => { const out = []; for await (const k of (await navigator.storage.getDirectory()).keys()) out.push(k); return out.sort(); },
};
window.ready = true;
</script>`,
);
const profile = mkdtempSync(join(tmpdir(), 'qi-bench-iso-'));
const mirror = await startHfMirror();
const server = await serveFolder(site);
const results = [];
const check = (name, ok, detail) => {
  results.push({ name, ok });
  console.log(`${ok ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(detail)}`);
};
let chrome;
const open = async (which) => {
  await chrome?.close();
  chrome = await launchChrome({ mirrorPort: mirror.port, profile });
  await chrome.navigate(`${server.url}?runtime=${which}`);
  await waitFor(chrome.evaluate, 'window.ready === true');
};
try {
  await open('a');
  await chrome.evaluate('iso.writeNotes()');
  await chrome.evaluate(`iso.client.load('whisper-tiny')`, { timeoutMs: 300_000 });
  await chrome.evaluate('iso.client.unload()');
  const stores = await chrome.evaluate('iso.stores()');
  check('runtime database holds the runtime stores and the app store only', JSON.stringify(stores) === JSON.stringify(['artifacts', 'deviceTests', 'notes', 'runs']), stores);
  await open('b'); // runtime B starts its store (removing files it doesn't know, in its own folder)
  await chrome.evaluate(`iso.client.load('kitten-tts-nano-0.8')`, { timeoutMs: 300_000 });
  await chrome.evaluate('iso.client.unload()');
  const folders = await chrome.evaluate('iso.folders()');
  check('each runtime has its own folder', folders.includes('models-a') && folders.includes('models-b'), folders);
  mirror.reset();
  await open('a');
  await chrome.evaluate(`iso.client.load('whisper-tiny')`, { timeoutMs: 300_000 });
  check("runtime B didn't delete runtime A's files (0 bytes downloaded)", mirror.bytesServed() === 0, { downloadedBytes: mirror.bytesServed() });
  await chrome.evaluate('iso.client.unload()');
  await chrome.evaluate(`iso.client.deleteModel('whisper-tiny')`);
  await open('a');
  const notes = await chrome.evaluate('iso.readNotes()');
  check('app notes survive loads, deletes and restarts', JSON.stringify(notes) === JSON.stringify(['shared', 'own']), notes);
  check('no page errors', chrome.problems.filter((p) => !/onnxruntime|VerifyEach|Rerunning|favicon/.test(p)).length === 0, chrome.problems.slice(0, 3));
} finally {
  await chrome?.close();
  await server.close();
  await mirror.close();
  rmSync(site, { recursive: true, force: true });
  rmSync(profile, { recursive: true, force: true });
}
const ok = results.every((r) => r.ok);
console.log(ok ? 'PASS isolation' : 'FAIL isolation');
process.exit(ok ? 0 : 1);
