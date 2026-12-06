// T1 acceptance (eval/SPEC.md): node eval/checks/t1.mjs <workspace> [out.json]
import { readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { crashWorkers, evalRoot, startCheck, wait, wer } from './lib.mjs';

const [workspace, out] = process.argv.slice(2);
const refs = JSON.parse(readFileSync(join(evalRoot, 'fixtures/librispeech.json'), 'utf8'));
const files = [...refs.clips.map((c) => c.file), refs.long.file];
const c = await startCheck(workspace, { fixtures: files });
try {
  await c.open();
  const load = await c.call('evalApi.load()');
  c.record('load', !load.error, load.error);
  const hyps = [];
  const t = Date.now();
  for (const clip of refs.clips) {
    const r = await c.call(`evalApi.transcribe(${JSON.stringify(clip.file)})`);
    hyps.push(r.error ? '' : String(r.value));
  }
  const seconds = (Date.now() - t) / 1000;
  const w = wer(refs.clips.map((x) => x.text), hyps);
  c.record('1. WER <= 0.15 on the 5 clips', w <= 0.15, { wer: w, hyps, secondsForClips: seconds });
  // 2. Cancel during the long clip: settle within 3 s.
  const cancel = await c.call(`(async () => {
    // Cancel while the request is still running: try shorter delays until one lands mid-request.
    for (const delay of [800, 300, 100, 30, 0]) {
      let settled = false;
      const p = evalApi.transcribe(${JSON.stringify(refs.long.file)}).then(() => 'resolved', (e) => 'rejected: ' + e.message).finally(() => (settled = true));
      await new Promise((r) => setTimeout(r, delay));
      if (settled) continue;
      const at = performance.now();
      await evalApi.cancel();
      const outcome = await Promise.race([p, new Promise((r) => setTimeout(() => r('still running after 3 s'), 3000))]);
      return { outcome, ms: Math.round(performance.now() - at), delay };
    }
    return { outcome: 'finished before any cancel could be sent' };
  })()`);
  c.record('2. cancel settles within 3 s', !cancel.error && cancel.value?.ms !== undefined && !/still running/.test(cancel.value.outcome), cancel.value ?? cancel.error);
  // 3. Unload, reload the page, load: nothing downloaded.
  const unload = await c.call('evalApi.unload()');
  c.mirror.reset();
  await c.open();
  const reload = await c.call('evalApi.load()');
  const again = await c.call(`evalApi.transcribe(${JSON.stringify(refs.clips[0].file)})`);
  c.record('3. reload uses saved files (0 bytes downloaded)', !unload.error && !reload.error && c.mirror.bytesServed() === 0 && !again.error, {
    unload: unload.error,
    reload: reload.error,
    downloadedBytes: c.mirror.bytesServed(),
    transcript: again.value ?? again.error,
  });
  // 4. Crash the worker; the next load and transcribe succeed.
  const workers = await crashWorkers(c.chrome);
  await wait(2000);
  const l2 = await c.call('evalApi.load()', 300_000);
  const t2 = await c.call(`evalApi.transcribe(${JSON.stringify(refs.clips[1].file)})`, 300_000);
  c.record('4. recovers after a worker crash', workers.length > 0 && !l2.error && !t2.error && /quilter/i.test(String(t2.value)), {
    workersCrashed: workers.length,
    load: l2.error,
    transcript: t2.value ?? t2.error,
  });
  const audioSeconds = refs.clips.reduce((n, x) => n + (statSync(join(evalRoot, 'fixtures', x.file)).size - 44) / 2 / 16000, 0);
  c.record('performance: real-time factor (5 clips, including fetching)', true, { rtf: +(seconds / audioSeconds).toFixed(3), seconds, audioSeconds });
} catch (err) {
  c.record('check ran', false, String(err.message ?? err));
}
await c.finish(out);
process.exit(0);
