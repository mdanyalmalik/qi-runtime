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

/**
 * `extensions`: unpacked extension folders to load. Branded Chrome ignores --load-extension, so those launches talk
 * DevTools over a pipe (--remote-debugging-pipe), where Extensions.loadUnpacked is allowed.
 */
export async function launchChrome({ mirrorPort, profile, headless = true, extraArgs = [], extensions = [] } = {}) {
  const dir = profile ?? mkdtempSync(join(tmpdir(), 'qi-bench-eval-'));
  const port = 9300 + Math.floor(Math.random() * 600);
  const pipe = extensions.length > 0;
  const args = [
    ...(headless ? ['--headless=new'] : []),
    ...(pipe ? ['--remote-debugging-pipe', '--enable-unsafe-extension-debugging'] : [`--remote-debugging-port=${port}`]),
    `--user-data-dir=${dir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--ignore-certificate-errors',
    '--enable-unsafe-webgpu',
    ...(mirrorPort ? [`--host-resolver-rules=MAP huggingface.co 127.0.0.1:${mirrorPort}`] : []),
    ...extraArgs,
    'about:blank',
  ];
  const proc = spawn(CHROME, args, { stdio: pipe ? ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] : 'ignore' });
  /** The page's DevTools session (pipe mode: the browser connection with a session attached to the page). */
  let pageSession;
  let ws;
  if (pipe) {
    // Messages are JSON, each ended by a NUL byte: written to fd 3, read from fd 4.
    const listeners = [];
    let buffered = '';
    proc.stdio[4].on('data', (chunk) => {
      buffered += chunk.toString('utf8');
      let end;
      while ((end = buffered.indexOf('\0')) >= 0) {
        const data = buffered.slice(0, end);
        buffered = buffered.slice(end + 1);
        for (const l of listeners) l({ data });
      }
    });
    ws = { send: (text) => proc.stdio[3].write(`${text}\0`), close: () => {}, set onmessage(fn) { listeners.push(fn); } };
  } else {
    let target;
    for (let i = 0; i < 150 && !target; i++) {
      try {
        target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === 'page');
      } catch {}
      if (!target) await wait(100);
    }
    if (!target) throw new Error('Chrome did not start');
    ws = new WebSocket(target.webSocketDebuggerUrl);
  }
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
  if (!pipe) {
    await new Promise((r, j) => {
      ws.onopen = r;
      ws.onerror = j;
    });
  }
  const sendRaw = (method, params = {}, sessionId) =>
    new Promise((r) => {
      const n = ++id;
      pending.set(n, r);
      ws.send(JSON.stringify({ id: n, method, params, ...(sessionId && { sessionId }) }));
    });
  const extensionIds = [];
  if (pipe) {
    for (const path of extensions) {
      const loaded = await sendRaw('Extensions.loadUnpacked', { path });
      if (!loaded.result?.id) throw new Error(`Extensions.loadUnpacked failed: ${JSON.stringify(loaded.error ?? loaded)}`);
      extensionIds.push(loaded.result.id);
    }
    const { targetId } = (await sendRaw('Target.createTarget', { url: 'about:blank' })).result;
    pageSession = (await sendRaw('Target.attachToTarget', { targetId, flatten: true })).result.sessionId;
  }
  /** Page-level commands go to the page's session in pipe mode; `sessionId` picks another (a worker). */
  const send = (method, params = {}, sessionId) => sendRaw(method, params, sessionId ?? (method.startsWith('Target.') ? undefined : pageSession));
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  await sendRaw('Target.setAutoAttach', { autoAttach: true, waitForDebuggerOnStart: false, flatten: true }, pageSession);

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
  return { evaluate, evaluateInWorkers, workerCount: () => workers.size, navigate, send, problems, consoleLines, close, profileDir: dir, extensionIds };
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
