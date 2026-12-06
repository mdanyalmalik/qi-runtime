// A stand-in for huggingface.co for browser checks (tools/smoke.mjs, eval/): every run downloads models from it, so runs get the same files at
// the same speed and the checks can see what was downloaded. Chrome is pointed at it with --host-resolver-rules
// (chrome.mjs); it answers HTTPS for huggingface.co with a throwaway self-signed certificate (Chrome runs with
// --ignore-certificate-errors).
//
// Files come from qi-runtime's reference cache (tools/reference/.cache/<owner>__<repo>/<revision>/<path>), else from
// eval/.cache/hf/ (same layout), else they're fetched from the real huggingface.co once and kept there.
// `/api/...` requests are passed through. Every response is counted (bytes by path) for the checks.

import { execFileSync } from 'node:child_process';
import { createReadStream, existsSync, mkdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import { dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const runtimeRoot = resolve(here, '../..'); // tools/browser → the repository
/** Where files are looked for; the last is also where fetched files are kept. */
const DEFAULT_CACHES = [join(runtimeRoot, 'tools/reference/.cache'), join(runtimeRoot, 'eval/.cache/hf')];
let caches = DEFAULT_CACHES;

function certificate() {
  const dir = join(caches.at(-1), '..', 'cert');
  const cert = join(dir, 'cert.pem');
  const key = join(dir, 'key.pem');
  if (!existsSync(cert)) {
    mkdirSync(dir, { recursive: true });
    execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '30', '-subj', '/CN=huggingface.co', '-keyout', key, '-out', cert], { stdio: 'ignore' });
  }
  return { cert: readFileSync(cert), key: readFileSync(key) };
}

/** Starts the mirror; resolves to { port, served: Map<path, bytes>, reset(), close() }. */
export async function startHfMirror({ port = 0, log = false, cacheDirs } = {}) {
  if (cacheDirs) caches = cacheDirs;
  const served = new Map();
  const server = createServer(certificate(), async (req, res) => {
    const url = new URL(req.url, 'https://huggingface.co');
    res.setHeader('access-control-allow-origin', '*');
    res.setHeader('access-control-expose-headers', 'content-length, content-range, etag, x-repo-commit, x-linked-size');
    res.setHeader('access-control-allow-headers', 'range, content-type');
    res.setHeader('cross-origin-resource-policy', 'cross-origin');
    if (req.method === 'OPTIONS') return res.writeHead(204).end();
    const match = /^\/([^/]+)\/([^/]+)\/resolve\/([^/]+)\/(.+)$/.exec(decodeURIComponent(url.pathname));
    if (!match) return passThrough(url, req, res);
    const [, owner, repo, revision, path] = match;
    let file = locate(`${owner}__${repo}`, revision, path);
    if (!file) {
      try {
        file = await fetchOnce(`${owner}/${repo}`, revision, path);
      } catch (err) {
        res.writeHead(404).end(String(err));
        return;
      }
    }
    const size = statSync(file).size;
    const range = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range ?? '');
    const start = range ? Number(range[1]) : 0;
    const end = range && range[2] ? Math.min(Number(range[2]), size - 1) : size - 1;
    res.writeHead(range ? 206 : 200, {
      'content-length': end - start + 1,
      'content-type': 'application/octet-stream',
      'accept-ranges': 'bytes',
      etag: `"${revision}-${size}"`,
      ...(range && { 'content-range': `bytes ${start}-${end}/${size}` }),
    });
    if (req.method === 'HEAD') return res.end();
    const key = `${owner}/${repo}/${revision}/${path}`;
    served.set(key, (served.get(key) ?? 0) + (end - start + 1));
    if (log) console.log(`[hf-mirror] ${key} ${start}-${end}`);
    createReadStream(file, { start, end }).pipe(res);
  });
  await new Promise((r) => server.listen(port, '127.0.0.1', r));
  return {
    port: server.address().port,
    served,
    bytesServed: () => [...served.values()].reduce((a, b) => a + b, 0),
    reset: () => served.clear(),
    close: () => new Promise((r) => {
      server.closeAllConnections();
      server.close(r);
    }),
  };
}

function locate(dir, revision, path) {
  for (const cache of caches) {
    const file = resolve(cache, dir, revision, path);
    if (file.startsWith(resolve(cache) + sep) && existsSync(file) && statSync(file).isFile()) return file;
  }
  return null;
}

const inflight = new Map();

/** Downloads a file from the real huggingface.co into eval/.cache/hf/ (once). */
function fetchOnce(repo, revision, path) {
  const key = `${repo}/${revision}/${path}`;
  if (!inflight.has(key)) {
    inflight.set(
      key,
      (async () => {
        const response = await fetch(`https://huggingface.co/${repo}/resolve/${revision}/${path}`);
        if (!response.ok) throw new Error(`huggingface.co: HTTP ${response.status} for ${key}`);
        const target = join(caches[1], repo.replace('/', '__'), revision, path);
        mkdirSync(dirname(target), { recursive: true });
        writeFileSync(`${target}.part`, Buffer.from(await response.arrayBuffer()));
        renameSync(`${target}.part`, target);
        return target;
      })().finally(() => inflight.delete(key)),
    );
  }
  return inflight.get(key);
}

async function passThrough(url, req, res) {
  try {
    const response = await fetch(`https://huggingface.co${url.pathname}${url.search}`, { method: req.method });
    res.writeHead(response.status, { 'content-type': response.headers.get('content-type') ?? 'application/octet-stream' });
    res.end(Buffer.from(await response.arrayBuffer()));
  } catch (err) {
    res.writeHead(502).end(String(err));
  }
}
