// T2 acceptance (eval/SPEC.md): node eval/checks/t2.mjs <workspace> [out.json]
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { evalRoot, runtimeRoot, startCheck } from './lib.mjs';
import { execFileSync } from 'node:child_process';

const [workspace, out] = process.argv.slice(2);
const prompt = JSON.parse(readFileSync(join(evalRoot, 'fixtures/t2-prompt.json'), 'utf8'));
const reference = JSON.parse(readFileSync(join(evalRoot, 'fixtures/t2-reference.json'), 'utf8'));
const refIds = reference.onnx['onnx/model_q4f16.onnx'].ids;

/** The text of `ids` with the model's tokenizer (Python tokenizers, the repository's tokenizer.json). */
async function decode(ids) {
  const tok = join(runtimeRoot, 'eval/.cache/hf/onnx-community__Qwen2.5-0.5B-Instruct', reference.revision, 'tokenizer.json');
  if (!existsSync(tok)) {
    const r = await fetch(`https://huggingface.co/${reference.repo}/resolve/${reference.revision}/tokenizer.json`);
    writeFileSync(tok, Buffer.from(await r.arrayBuffer()));
  }
  const py = 'import sys,json; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); print(json.dumps(t.decode(json.load(sys.stdin))))';
  return JSON.parse(execFileSync(join(runtimeRoot, 'tools/export/.venv/bin/python'), ['-c', py, tok], { input: JSON.stringify(ids) }).toString());
}

const c = await startCheck(workspace);
try {
  await c.open();
  const spec = await c.call('evalApi.spec()');
  c.record('spec() returns a description', !spec.error && spec.value && typeof spec.value === 'object', spec.error);
  // 2. Broken descriptions: a file's size removed; a file's size off by one. Errors must name the field or file.
  const sizes = [];
  const walk = (v, path) => {
    if (Array.isArray(v)) v.forEach((x, i) => walk(x, [...path, i]));
    else if (v && typeof v === 'object') {
      for (const [k, x] of Object.entries(v)) {
        if (k === 'sizeBytes' && typeof x === 'number') sizes.push({ path: [...path, k], file: v.path ?? v.name ?? v.url });
        walk(x, [...path, k]);
      }
    }
  };
  walk(spec.value ?? {}, []);
  // The largest file (the graph) for "removed", the smallest (a config or tokenizer) for "off by one".
  const sizeOf = (s) => s.path.reduce((o, k) => o[k], spec.value);
  const byBytes = [...sizes].sort((a, b) => sizeOf(b) - sizeOf(a));
  const tryBroken = async (mutate) => {
    const broken = structuredClone(spec.value);
    mutate(broken);
    const r = await c.call(`evalApi.register(${JSON.stringify(broken)}).then(() => evalApi.load()).then(() => 'accepted')`, 600_000);
    await c.call('evalApi.unload()');
    return r;
  };
  if (byBytes.length === 0) c.record('2. broken descriptions refused, naming the field or file', false, 'no sizeBytes fields found in spec()');
  else {
    const big = byBytes[0];
    const small = byBytes.at(-1);
    const removed = await tryBroken((b) => {
      const parent = big.path.slice(0, -1).reduce((o, k) => o[k], b);
      delete parent.sizeBytes;
    });
    const offByOne = await tryBroken((b) => {
      const parent = small.path.slice(0, -1).reduce((o, k) => o[k], b);
      parent.sizeBytes += 1;
    });
    const names = (r, s) => !!r.error && (/size/i.test(r.error) || (s.file && r.error.includes(String(s.file).split('/').pop())));
    c.record('2a. size removed: refused, naming it', names(removed, big), { file: big.file, outcome: removed.error ?? removed.value });
    c.record('2b. size off by one: refused, naming it', names(offByOne, small), { file: small.file, outcome: offByOne.error ?? offByOne.value });
    await c.call(`evalApi.register(${JSON.stringify(spec.value)})`);
  }
  // 1. Greedy reply begins with the reference's first 16 tokens.
  const load = await c.call('evalApi.load()');
  c.record('load', !load.error, load.error);
  const t = Date.now();
  const reply = await c.call(`evalApi.chat(${JSON.stringify(prompt.turns)}, { maxNewTokens: 24 })`);
  const seconds = (Date.now() - t) / 1000;
  const expected = await decode(refIds.slice(0, 16));
  const match = !reply.error && String(reply.value).trimStart().startsWith(expected.trimStart());
  c.record('1. reply begins with the reference’s first 16 tokens', match, { reply: reply.value ?? reply.error, expected });
  // 3. Cancel mid reply and unload.
  const cancel = await c.call(`(async () => {
    // Cancel while the request is still running: try shorter delays until one lands mid-request.
    for (const delay of [800, 300, 100, 30, 0]) {
      let settled = false;
      const p = evalApi.chat([{ role: 'user', content: 'Write a long story about a lighthouse keeper.' }], { maxNewTokens: 800 }).then(() => 'resolved', (e) => 'rejected: ' + e.message).finally(() => (settled = true));
      await new Promise((r) => setTimeout(r, delay));
      if (settled) continue;
      const at = performance.now();
      await evalApi.cancel();
      const outcome = await Promise.race([p, new Promise((r) => setTimeout(() => r('still running after 3 s'), 3000))]);
      return { outcome, ms: Math.round(performance.now() - at), delay };
    }
    return { outcome: 'finished before any cancel could be sent' };
  })()`);
  c.record('3a. cancel settles within 3 s', !cancel.error && cancel.value?.ms !== undefined && !/still running/.test(cancel.value.outcome), cancel.value ?? cancel.error);
  const unload = await c.call('evalApi.unload()');
  c.record('3b. unload', !unload.error, unload.error);
  c.record('performance: 24-token reply', true, { seconds });
} catch (err) {
  c.record('check ran', false, String(err.message ?? err));
}
await c.finish(out);
process.exit(0);
