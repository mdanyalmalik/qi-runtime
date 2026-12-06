// Shared by the acceptance checks (t1/t2/t3.mjs). The agents never see this folder.
// A check takes the run's workspace (runtime/, app/, fixtures/), builds the app if it has a build script, serves
// app/serve/ with the task's fixtures next to it, and drives window.evalApi in Chrome through the local Hugging Face
// mirror. Results: one record per acceptance item, written as JSON.

import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { startHfMirror } from '../../tools/browser/hf-mirror.mjs';
import { serveFolder } from '../../tools/browser/static-server.mjs';
import { launchChrome, waitFor } from '../../tools/browser/chrome.mjs';

export const evalRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
export const runtimeRoot = resolve(evalRoot, '..');

export async function startCheck(workspace, { fixtures = [] } = {}) {
  const app = join(workspace, 'app');
  const results = [];
  const record = (item, ok, detail) => {
    results.push({ item, ok: !!ok, ...(detail !== undefined && { detail }) });
    console.log(`${ok ? 'PASS' : 'FAIL'} ${item}${detail !== undefined ? ` ${JSON.stringify(detail).slice(0, 300)}` : ''}`);
  };
  if (existsSync(join(app, 'package.json')) && JSON.parse(readFileSync(join(app, 'package.json'), 'utf8')).scripts?.build) {
    execFileSync('npm', ['install', '--no-audit', '--no-fund'], { cwd: app, stdio: 'inherit' });
    execFileSync('npm', ['run', 'build'], { cwd: app, stdio: 'inherit' });
  }
  if (!existsSync(join(app, 'serve', 'index.html'))) throw new Error('app/serve/index.html is missing');
  const site = mkdtempSync(join(tmpdir(), 'qi-check-site-'));
  cpSync(join(app, 'serve'), site, { recursive: true, dereference: true });
  for (const f of fixtures) cpSync(join(evalRoot, 'fixtures', f), join(site, f), { recursive: true });
  const profile = mkdtempSync(join(tmpdir(), 'qi-bench-check-'));
  const mirror = await startHfMirror();
  const server = await serveFolder(site);
  let chrome = null;
  const open = async () => {
    await chrome?.close();
    chrome = await launchChrome({ mirrorPort: mirror.port, profile });
    await chrome.navigate(server.url);
    await waitFor(chrome.evaluate, 'window.evalApi !== undefined', { timeoutMs: 60_000 });
    return chrome;
  };
  return {
    results,
    record,
    mirror,
    open,
    get chrome() {
      return chrome;
    },
    /** Evaluates in the page; returns { value } or { error }. */
    async call(expression, timeoutMs = 900_000) {
      try {
        return { value: await chrome.evaluate(expression, { timeoutMs }) };
      } catch (err) {
        return { error: String(err.message ?? err).slice(0, 1000) };
      }
    },
    async finish(outFile) {
      const problems = chrome?.problems ?? [];
      await chrome?.close();
      await server.close();
      await mirror.close();
      rmSync(site, { recursive: true, force: true });
      rmSync(profile, { recursive: true, force: true });
      const summary = { passed: results.filter((r) => r.ok).length, total: results.length, results, pageErrors: problems.slice(0, 20) };
      if (outFile) writeFileSync(outFile, JSON.stringify(summary, null, 1) + '\n');
      console.log(`${summary.passed}/${summary.total} passed`);
      return summary;
    },
  };
}

/** Word error rate with Whisper's English normalizer (tools/export/asr_eval.py, Python: jiwer + transformers). */
export function wer(refs, hyps) {
  const out = execFileSync(join(runtimeRoot, 'tools/export/.venv/bin/python'), ['-c', 'import sys,json; sys.path.insert(0, sys.argv[1]); import asr_eval; d=json.load(sys.stdin); print(asr_eval.wer(d["refs"], d["hyps"]))', join(runtimeRoot, 'tools/export')], {
    input: JSON.stringify({ refs, hyps }),
  });
  return Number(out.toString().trim());
}

/** Crashes the library's worker(s) with an uncaught error, as a fault in the worker would. */
export async function crashWorkers(chrome) {
  return chrome.evaluateInWorkers(`setTimeout(() => { throw new Error('eval: simulated crash'); })`);
}

export const wait = (ms) => new Promise((r) => setTimeout(r, ms));
