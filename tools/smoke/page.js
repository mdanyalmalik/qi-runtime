// The smoke check's page (tools/smoke.mjs): the built runtime (./qi/index.js, no bundler) with the model to check
// registered if it has a spec (./spec.json). tools/smoke.mjs calls these helpers through the DevTools protocol.

import { RuntimeClient, decodeWav, toMono, resample, findAnyModel, defaultImageSettings, RuntimeError } from './qi/index.js';

const config = await (await fetch('./smoke-config.json')).json();
const client = new RuntimeClient({ models: config.spec ? [config.spec] : [] });

async function audio(file) {
  const wav = decodeWav(await (await fetch(`./fixtures/${file}`)).arrayBuffer());
  return resample(toMono(wav.channels), wav.sampleRate);
}

/** A short request of the model's task, and a long one (to cancel). */
async function requests(task, spec) {
  switch (task) {
    case 'transcribe':
      return {
        name: 'speech.transcribe',
        short: { audio: await audio('librispeech-0.wav'), language: spec.languages.some(([c]) => c === 'en') ? 'en' : undefined },
        long: { audio: await audio('long.wav') },
        check: (r) => /quilter/i.test(r.text) || `transcript "${r.text}" doesn't mention Quilter`,
      };
    case 'speech':
      return {
        name: 'speech.generate',
        short: { text: 'Hello, this is a short test.', settings: spec.defaults },
        long: { text: 'This is a much longer piece of text. '.repeat(20), settings: spec.defaults },
        check: (r, progress) => progress.reduce((n, p) => n + p.audio.length, 0) > r.sampleRate * 0.5 || 'less than half a second of audio',
      };
    case 'chat':
      return {
        name: 'chat.generate',
        short: { turns: [{ role: 'user', content: 'What is the capital of France? Answer in one word.' }], options: { maxNewTokens: 16, temperature: 0, topP: 1, repetitionPenalty: 1 } },
        long: { turns: [{ role: 'user', content: 'Write a long story about a lighthouse.' }], options: { maxNewTokens: 600, temperature: 0, topP: 1, repetitionPenalty: 1 } },
        check: (r) => /paris/i.test(r.text) || `reply "${r.text}" doesn't say Paris`,
      };
    case 'image': {
      const settings = { ...defaultImageSettings(spec), seed: 1 };
      return {
        name: 'image.generate',
        short: { prompt: 'a red apple on a table', settings },
        long: { prompt: 'a lighthouse at night', settings },
        check: (r) => r.width > 0 || 'no image',
      };
    }
  }
}

window.smoke = {
  client,
  status: () => client.getStatus(),
  storage: () => client.getStorage(),
  async load() {
    const t = performance.now();
    const r = await client.load(config.modelId);
    return { ms: Math.round(performance.now() - t), processor: r.processor, downloadedBytes: r.downloadedBytes };
  },
  async run() {
    const model = findAnyModel(config.modelId);
    const req = await requests(model.task, model.spec);
    const progress = [];
    const t = performance.now();
    const r = await client.run(req.name, req.short, (p) => progress.push(p)).result;
    const ok = req.check(r, progress);
    return { ms: Math.round(performance.now() - t), ok: ok === true, detail: ok === true ? undefined : ok, text: r.text };
  },
  /** Starts the long request, cancels it at its first progress (or after 1.5 s), and times how long it takes to stop. */
  async cancel() {
    const model = findAnyModel(config.modelId);
    const req = await requests(model.task, model.spec);
    let cancelledAt = 0;
    let handle;
    const cancel = () => {
      if (cancelledAt) return;
      cancelledAt = performance.now();
      handle.cancel();
    };
    handle = client.run(req.name, req.long, cancel);
    setTimeout(cancel, 1500);
    const outcome = await handle.result.then(
      (r) => `resolved (${r.finishReason ?? 'done'})`,
      (e) => `rejected (${e instanceof RuntimeError ? e.code : e})`,
    );
    return { outcome, stopMs: Math.round(performance.now() - cancelledAt), stateAfter: client.getStatus().state };
  },
  /** The model's other tasks, each with a minimal check (chat: 'chat.count-tokens'). */
  async extraTasks() {
    const model = findAnyModel(config.modelId);
    if (model.task !== 'chat') return [];
    const turns = [{ role: 'user', content: 'Hello there.' }];
    const one = await client.run('chat.count-tokens', { turns }).result;
    const two = await client.run('chat.count-tokens', { turns: [...turns, { role: 'assistant', content: 'Hi!' }, ...turns] }).result;
    return [{ task: 'chat.count-tokens', ok: one.tokens > 2 && two.tokens > one.tokens, value: [one.tokens, two.tokens] }];
  },
  /** Cancels the long request and unloads straight away: the unload must wait for the request to stop, not fail. */
  async cancelThenUnload() {
    const model = findAnyModel(config.modelId);
    const req = await requests(model.task, model.spec);
    const handle = client.run(req.name, req.long, () => {});
    handle.result.catch(() => {});
    await new Promise((r) => setTimeout(r, 300));
    handle.cancel();
    return client.unload().then(() => client.getStatus().state, (e) => `unload failed: ${e.code} ${e.message}`);
  },
  /** Starts the long request; the caller then closes the worker without an error (silent death). */
  startLong() {
    const model = findAnyModel(config.modelId);
    window.silentOutcome = requests(model.task, model.spec).then((req) =>
      client.run(req.name, req.long, () => {}).result.then(() => 'resolved', (e) => (e instanceof RuntimeError ? e.code : String(e))),
    );
    return true;
  },
  unload: () => client.unload().then(() => client.getStatus().state),
  deleteModel: () => client.deleteModel(config.modelId).then(() => client.getStorage().models[config.modelId] ?? null),
};
window.smokeReady = true;
