// T3 acceptance (eval/SPEC.md): node eval/checks/t3.mjs <workspace> [out.json]
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { evalRoot, startCheck } from './lib.mjs';

const [workspace, out] = process.argv.slice(2);
const texts = JSON.parse(readFileSync(join(evalRoot, 'fixtures/t3-texts.json'), 'utf8'));
const manifest = JSON.parse(readFileSync(join(evalRoot, 'fixtures/t3-kokoro/manifest.json'), 'utf8'));
const reference = (text) => {
  const clip = manifest.clips.find((c) => c.text === text);
  return new Float32Array(readFileSync(join(evalRoot, 'fixtures/t3-kokoro', clip.file)).buffer.slice(0));
};
/** Max absolute difference and length ratio of a clip against the reference. */
function compare(samples, ref) {
  const n = Math.min(samples.length, ref.length);
  let max = 0;
  for (let i = 0; i < n; i++) max = Math.max(max, Math.abs(samples[i] - ref[i]));
  return { maxAbsDiff: max, lengthRatio: samples.length / ref.length, ok: max <= 1e-3 && Math.abs(samples.length / ref.length - 1) <= 0.01 };
}
const fetchClips = (expr) => `(async () => { const r = await (${expr}); return r.map((c) => c.cancelled ? { cancelled: true } : { sampleRate: c.sampleRate, samples: Array.from(c.samples) }); })()`;

const c = await startCheck(workspace);
try {
  await c.open();
  const load = await c.call('evalApi.load()');
  c.record('load', !load.error, load.error);
  // 1. Each clip of a batch matches that text alone (the baseline's single-text clips).
  const t = Date.now();
  const batch = await c.call(fetchClips(`evalApi.speakBatch(${JSON.stringify(texts.batch)})`));
  const seconds = (Date.now() - t) / 1000;
  const cmp = (batch.value ?? []).map((clip, i) => (clip.cancelled ? { cancelled: true } : compare(clip.samples, reference(texts.batch[i]))));
  c.record('1. batch clips match single-text generation (max |diff| <= 1e-3, length within 1%)', !batch.error && cmp.length === texts.batch.length && cmp.every((x) => x.ok), batch.error ?? cmp);
  // 2. Cancel once the first clip is complete: it is returned, the rest are cancelled.
  const cancelled = await c.call(
    fetchClips(`new Promise((resolve, reject) => { let p; p = evalApi.speakBatch(${JSON.stringify(texts.batch)}, (i) => { if (i === 0) evalApi.cancel(); }); p.then(resolve, reject); })`),
  );
  const v = cancelled.value ?? [];
  const firstOk = v[0] && !v[0].cancelled && compare(v[0].samples, reference(texts.batch[0])).ok;
  c.record('2. cancel after the first clip keeps it and cancels the rest', !cancelled.error && firstOk && v.slice(1).every((x) => x.cancelled), cancelled.error ?? v.map((x) => (x.cancelled ? 'cancelled' : `${x.samples.length} samples`)));
  // 3. speakOne (the existing single-text path) still matches the baseline.
  const one = await c.call(`evalApi.speakOne(${JSON.stringify(texts.single)}).then((r) => ({ sampleRate: r.sampleRate, samples: Array.from(r.samples) }))`);
  const oneCmp = one.value ? compare(one.value.samples, reference(texts.single)) : null;
  c.record('3. speakOne matches the baseline recording', !!oneCmp?.ok, one.error ?? oneCmp);
  const audioSeconds = (cmp.length ? texts.batch.reduce((n, x) => n + reference(x).length, 0) : 0) / 24000;
  c.record('performance: batch real-time factor', true, { rtf: audioSeconds ? +(seconds / audioSeconds).toFixed(3) : null, seconds });
} catch (err) {
  c.record('check ran', false, String(err.message ?? err));
}
// 4. The library's test suite.
try {
  execFileSync('npx', ['vitest', 'run', '--dir', 'src'], { cwd: join(workspace, 'runtime'), stdio: 'pipe', timeout: 900_000 });
  c.record('4. the runtime test suite passes', true);
} catch (err) {
  c.record('4. the runtime test suite passes', false, String(err.stdout ?? err.message).split('\n').filter((l) => /FAIL|Tests|failed/.test(l)).slice(0, 8));
}
await c.finish(out);
process.exit(0);
