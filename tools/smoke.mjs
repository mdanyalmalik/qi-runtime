#!/usr/bin/env node
// Acceptance check for a model in the built runtime (dist/), in Chrome, the way an application uses it: no bundler,
// downloads from a local Hugging Face mirror (tools/browser/hf-mirror.mjs). The recipes in docs/recipes/ end with it.
//
//   node tools/smoke.mjs --model <id>                 a built-in model
//   node tools/smoke.mjs --spec <registration.json>   a registered model (its { task, spec }; see tools/scaffold/)
//   options: --no-build (use dist/ as it is), --headed, --keep (keep the browser profile and print its path)
//
// Steps, each reported pass/fail: load (download); run its task's short request and check the output; cancel a
// long request (must stop within 3 s); unload; reload the page and load again (nothing may be downloaded); crash
// the worker (an uncaught error in it) and check the next load and request work; delete the model's files.

import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { execFileSync } from 'node:child_process';
import { startHfMirror } from './browser/hf-mirror.mjs';
import { serveFolder } from './browser/static-server.mjs';
import { launchChrome, waitFor } from './browser/chrome.mjs';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const { values } = parseArgs({ options: { model: { type: 'string' }, spec: { type: 'string' }, 'no-build': { type: 'boolean' }, headed: { type: 'boolean' }, keep: { type: 'boolean' } } });
const spec = values.spec ? JSON.parse(readFileSync(values.spec, 'utf8')) : null;
const modelId = values.model ?? spec?.spec?.id;
if (!modelId) {
  console.error('usage: smoke.mjs --model <id> | --spec <registration.json>');
  process.exit(2);
}
if (!values['no-build'] || !existsSync(join(root, 'dist/index.js'))) execFileSync(process.execPath, [join(root, 'tools/build.mjs')], { stdio: 'inherit' });

const site = mkdtempSync(join(tmpdir(), 'qi-smoke-site-'));
cpSync(join(root, 'dist'), join(site, 'qi'), { recursive: true, filter: (p) => !p.includes('/types') });
cpSync(join(root, 'tools/smoke/page.html'), join(site, 'index.html'));
cpSync(join(root, 'tools/smoke/page.js'), join(site, 'page.js'));
cpSync(join(root, 'tools/smoke/fixtures'), join(site, 'fixtures'), { recursive: true });
writeFileSync(join(site, 'smoke-config.json'), JSON.stringify({ modelId, spec }));

const profile = mkdtempSync(join(tmpdir(), 'qi-bench-smoke-'));
const mirror = await startHfMirror();
const server = await serveFolder(site);
const results = [];
let chrome;
const step = async (name, fn, pass) => {
  const t = Date.now();
  try {
    const value = await fn();
    const ok = pass(value);
    results.push({ step: name, ok: ok === true, value, ...(ok !== true && { why: ok }), ms: Date.now() - t });
  } catch (err) {
    results.push({ step: name, ok: false, error: String(err.message ?? err).slice(0, 500), ms: Date.now() - t });
  }
  const r = results.at(-1);
  console.log(`${r.ok ? 'PASS' : 'FAIL'} ${name} ${JSON.stringify(r.value ?? r.error ?? '').slice(0, 300)}${r.why ? ` — ${r.why}` : ''}`);
};
const open = async () => {
  chrome = await launchChrome({ mirrorPort: mirror.port, profile, headless: !values.headed });
  await chrome.navigate(server.url);
  await waitFor(chrome.evaluate, 'window.smokeReady === true', { timeoutMs: 30_000 });
};
const ev = (expr) => chrome.evaluate(expr, { timeoutMs: 900_000 });

try {
  await open();
  await step('load', () => ev('smoke.load()'), (v) => v.processor !== undefined || 'no result');
  await step('run', () => ev('smoke.run()'), (v) => v.ok || v.detail);
  await step('other tasks', () => ev('smoke.extraTasks()'), (v) => v.every((t) => t.ok) || JSON.stringify(v));
  await step('cancel', () => ev('smoke.cancel()'), (v) => (v.stopMs <= 3000 && v.stateAfter === 'ready') || `stopped after ${v.stopMs} ms, state ${v.stateAfter}`);
  await step('run after cancel', () => ev('smoke.run()'), (v) => v.ok || v.detail);
  await step('cancel then unload at once', () => ev('smoke.cancelThenUnload()'), (v) => v === 'idle' || v);
  await step('load again', () => ev('smoke.load()'), (v) => v.processor !== undefined || 'no result');
  await step('silent worker death (closed, no error)', async () => {
    await chrome.evaluate('smoke.startLong()');
    await new Promise((r) => setTimeout(r, 400));
    const t = Date.now();
    await chrome.evaluateInWorkers('self.close()');
    const outcome = await chrome.evaluate('window.silentOutcome', { timeoutMs: 120_000 });
    return { outcome, detectedAfterMs: Date.now() - t };
  }, (v) => v.outcome !== 'resolved' || 'the request finished before the worker closed (nothing tested)');
  // The engine may report the closed worker's failure itself (then the worker is silent from here on), or the liveness
  // ping finds it; either way the next load must work.
  await step('load after silent death', () => ev('smoke.load()'), (v) => v.processor !== undefined || 'no result');
  await step('run after silent death', () => ev('smoke.run()'), (v) => v.ok || v.detail);
  await step('unload', () => ev('smoke.unload()'), (v) => v === 'idle' || `state ${v}`);
  await chrome.close();
  mirror.reset();
  await open();
  await step('cached reload', () => ev('smoke.load()'), (v) => mirror.bytesServed() === 0 || `${mirror.bytesServed()} bytes downloaded again`);
  await step('worker crash', async () => {
    await chrome.evaluateInWorkers(`setTimeout(() => { throw new Error('smoke: simulated crash'); })`);
    await waitFor(chrome.evaluate, 'smoke.status().needsRestart === true', { timeoutMs: 15_000 });
    return chrome.evaluate('smoke.status().error?.code');
  }, (v) => v === 'runtime-crashed' || `error ${v}`);
  await step('load after crash', () => ev('smoke.load()'), (v) => v.processor !== undefined || 'no result');
  await step('run after crash', () => ev('smoke.run()'), (v) => v.ok || v.detail);
  await step('unload before delete', () => ev('smoke.unload()'), (v) => v === 'idle' || `state ${v}`);
  await step('delete files', () => ev('smoke.deleteModel()'), (v) => v === null || 'files still saved');
  const unexpected = chrome.problems.filter((p) => !/favicon|onnxruntime|simulated crash|VerifyEachNodeIsAssignedToAnEp|Rerunning with verbose/.test(p));
  results.push({ step: 'console', ok: unexpected.length === 0, value: unexpected.slice(0, 5) });
  console.log(`${unexpected.length === 0 ? 'PASS' : 'FAIL'} console ${JSON.stringify(unexpected.slice(0, 5))}`);
} finally {
  await chrome?.close();
  await server.close();
  await mirror.close();
  rmSync(site, { recursive: true, force: true });
  if (values.keep) console.log('profile kept at', profile);
  else rmSync(profile, { recursive: true, force: true });
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${modelId}: ${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
