// Verification: the Chrome extension example (examples/chrome-extension) with the built runtime copied in, loaded
// unpacked; its page transcribes a fixture clip, and a second launch with the same profile loads from storage.
//
//   node eval/verify/extension.mjs        (after npm run build)

import { cpSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startHfMirror } from '../../tools/browser/hf-mirror.mjs';
import { launchChrome, waitFor } from '../../tools/browser/chrome.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const ext = mkdtempSync(join(tmpdir(), 'qi-ext-'));
cpSync(join(root, 'examples/chrome-extension'), ext, { recursive: true });
cpSync(join(root, 'dist'), join(ext, 'qi-runtime'), { recursive: true, filter: (p) => !p.includes('/types') && !p.endsWith('.map') });
cpSync(join(root, 'eval/fixtures/librispeech-0.wav'), join(ext, 'clip.wav'));
const profile = mkdtempSync(join(tmpdir(), 'qi-bench-ext-'));
const mirror = await startHfMirror();
const out = {};
let chrome;
async function openApp() {
  chrome = await launchChrome({ mirrorPort: mirror.port, profile, extensions: [ext] });
  const id = chrome.extensionIds[0];
  await chrome.navigate(`chrome-extension://${id}/app.html`);
  await waitFor(chrome.evaluate, 'globalThis.transcriber !== undefined', { timeoutMs: 20_000 }).catch(async (err) => {
    console.error('page:', await chrome.evaluate('location.href').catch(String), chrome.problems, chrome.consoleLines);
    throw err;
  });
  return id;
}
try {
  out.extensionId = await openApp();
  out.first = await chrome.evaluate(`fetch('./clip.wav').then(r => r.arrayBuffer()).then(transcriber.transcribeWav)`, { timeoutMs: 300_000 });
  out.firstDownloaded = mirror.bytesServed();
  out.storage = await chrome.evaluate(`transcriber.client.getStorage().models['whisper-tiny']?.completeArtifacts`);
  await chrome.close();
  mirror.reset();
  await openApp();
  out.second = await chrome.evaluate(`fetch('./clip.wav').then(r => r.arrayBuffer()).then(transcriber.transcribeWav)`, { timeoutMs: 300_000 });
  out.secondDownloaded = mirror.bytesServed();
  out.problems = chrome.problems.filter((p) => !/onnxruntime|VerifyEach|Rerunning/.test(p));
} finally {
  await chrome?.close();
  await mirror.close();
  rmSync(ext, { recursive: true, force: true });
  rmSync(profile, { recursive: true, force: true });
}
console.log(JSON.stringify(out, null, 1));
const ok = /quilter/i.test(out.first) && /quilter/i.test(out.second) && out.firstDownloaded > 0 && out.secondDownloaded === 0 && out.problems.length === 0;
console.log(ok ? 'PASS extension' : 'FAIL extension');
process.exit(ok ? 0 : 1);
