// Serves a folder, opens it in Chrome (WebGPU, model downloads through the local Hugging Face mirror), evaluates the
// given expressions in the page in order, and prints their results and the page's errors.
//   node harness/open-app.mjs app/serve "evalApi.load()" "evalApi.transcribe('clip.wav')"
import { startHfMirror } from './hf-mirror.mjs';
import { serveFolder } from './static-server.mjs';
import { launchChrome, waitFor } from './chrome.mjs';

const [folder, ...expressions] = process.argv.slice(2);
import { existsSync, readFileSync } from 'node:fs';
const cachesFile = new URL('./caches.json', import.meta.url);
const mirror = await startHfMirror({ cacheDirs: existsSync(cachesFile) ? JSON.parse(readFileSync(cachesFile, 'utf8')) : [new URL('./.cache/hf', import.meta.url).pathname] });
const site = await serveFolder(folder);
const chrome = await launchChrome({ mirrorPort: mirror.port });
try {
  await chrome.navigate(site.url);
  await waitFor(chrome.evaluate, 'window.evalApi !== undefined', { timeoutMs: 30_000 }).catch(() => console.log('(window.evalApi did not appear)'));
  for (const e of expressions) {
    try {
      console.log('>', e, '\n', JSON.stringify(await chrome.evaluate(e, { timeoutMs: 900_000 }))?.slice(0, 4000));
    } catch (err) {
      console.log('>', e, '\n threw:', err.message.slice(0, 2000));
    }
  }
  console.log('downloaded bytes:', mirror.bytesServed());
  console.log('page errors:', JSON.stringify(chrome.problems, null, 1));
} finally {
  await chrome.close();
  await site.close();
  await mirror.close();
}
process.exit(0);
