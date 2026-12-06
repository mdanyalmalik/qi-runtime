// Drives Chrome over the DevTools protocol for the evaluation checks: one page, JavaScript evaluated in it, console
// errors and exceptions collected. Model downloads go to the local Hugging Face mirror (hf-mirror.mjs).
//
// Profiles: a fresh temporary one per launch (deleted at close) unless `profile` names a folder to keep, which a
// check uses to reload with what the browser saved.

import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = process.env.CHROME_PATH ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export async function launchChrome({ mirrorPort, profile, headless = true, extraArgs = [] } = {}) {
  const dir = profile ?? mkdtempSync(join(tmpdir(), 'qi-bench-eval-'));
  const port = 9300 + Math.floor(Math.random() * 600);
  const args = [
    ...(headless ? ['--headless=new'] : []),
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${dir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--ignore-certificate-errors',
    '--enable-unsafe-webgpu',
    ...(mirrorPort ? [`--host-resolver-rules=MAP huggingface.co 127.0.0.1:${mirrorPort}`] : []),
    ...extraArgs,
    'about:blank',
  ];
  const proc = spawn(CHROME, args, { stdio: 'ignore' });
  let target;
  for (let i = 0; i < 150 && !target; i++) {
    try {
      target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page');
    } catch {}
    if (!target) await wait(100);
  }
  if (!target) throw new Error('Chrome did not start');
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();
  const problems = [];
  const consoleLines = [];
  /** Attached dedicated workers' DevTools sessions, by target id. */
  const workers = new Map();
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.method === 'Target.attachedToTarget' && m.params.targetInfo.type === 'worker') workers.set(m.params.targetInfo.targetId, m.params.sessionId);
    if (m.method === 'Target.detachedFromTarget') for (const [k, v] of workers) if (v === m.params.sessionId) workers.delete(k);
    if (m.method === 'Runtime.exceptionThrown') problems.push(`exception: ${(m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text).slice(0, 400)}`);
    if (m.method === 'Runtime.consoleAPICalled') {
      const line = `${m.params.type}: ${m.params.args.map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 400)}`;
      consoleLines.push(line);
      if (m.params.type === 'error') problems.push(line);
    }
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') problems.push(`log: ${m.params.entry.text.slice(0, 300)} ${m.params.entry.url ?? ''}`);
    if (m.id && pending.has(m.id)) {
      pending.get(m.id)(m);
      pending.delete(m.id);
    }
  };
  await new Promise((r, j) => {
    ws.onopen = r;
    ws.onerror = j;
  });
  const send = (method, params = {}, sessionId) =>
    new Promise((r) => {
      const n = ++id;
      pending.set(n, r);
      ws.send(JSON.stringify({ id: n, method, params, ...(sessionId && { sessionId }) }));
    });
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  await send('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true });

  /** Evaluates `expression` (awaiting a promise); throws with the page's error if it throws. */
  const evaluate = async (expression, { timeoutMs = 600_000 } = {}) => {
    const call = send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    const m = await Promise.race([call, wait(timeoutMs).then(() => ({ timeout: true }))]);
    if (m.timeout) throw new Error(`timed out after ${timeoutMs} ms: ${expression.slice(0, 80)}`);
    if (m.result?.exceptionDetails) throw new Error(m.result.exceptionDetails.exception?.description ?? m.result.exceptionDetails.text);
    return m.result?.result?.value;
  };
  /** Evaluates `expression` in every dedicated worker the page has (e.g. to make one crash). */
  const evaluateInWorkers = async (expression) => {
    const out = [];
    for (const session of workers.values()) out.push((await send('Runtime.evaluate', { expression, returnByValue: true }, session)).result?.result?.value);
    return out;
  };
  const navigate = async (url) => {
    await send('Page.navigate', { url });
    await waitFor(evaluate, 'document.readyState === "complete"');
  };
  const close = async () => {
    try {
      ws.close();
    } catch {}
    proc.kill('SIGKILL');
    await wait(500);
    if (!profile) rmSync(dir, { recursive: true, force: true });
  };
  return { evaluate, evaluateInWorkers, workerCount: () => workers.size, navigate, send, problems, consoleLines, close, profileDir: dir };
}

/** Polls `expression` in the page until it's truthy. */
export async function waitFor(evaluate, expression, { timeoutMs = 60_000, everyMs = 200 } = {}) {
  const end = Date.now() + timeoutMs;
  for (;;) {
    try {
      const v = await evaluate(expression);
      if (v) return v;
    } catch {}
    if (Date.now() > end) throw new Error(`waited ${timeoutMs} ms for: ${expression}`);
    await wait(everyMs);
  }
}
