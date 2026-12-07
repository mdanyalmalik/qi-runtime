# qi-runtime

[![npm](https://img.shields.io/npm/v/qi-runtime)](https://www.npmjs.com/package/qi-runtime)
[![licence](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue)](LICENSE)

Run language, image, speech and speech-recognition models in a web page or browser extension, on the GPU (WebGPU)
or the CPU. qi-runtime downloads a model's files once, checks them, keeps them in the browser's storage, runs the
model in a worker, and recovers when the GPU or the worker fails. It's the runtime behind
[Quick Inference](https://github.com/mdanyalmalik/quick-inf).

It ships its own build of ONNX Runtime Web (1.30 with faster WebGPU kernels, below), so a page needs nothing else.

It's built to be extended by you or your coding agent. A new model of an architecture the runtime already runs is a
spec your app registers, with no runtime code. A new kind of request is one entry in a task table plus the engine
method. Every change has a recipe and a browser check. In a side-by-side test, coding agents doing the same tasks
used about 30% fewer tokens on this version than on the one before it, even when both versions came with equally
detailed instructions ([below](#built-for-extension-measured)).

## Install

qi-runtime is on npm as [`qi-runtime`](https://www.npmjs.com/package/qi-runtime):

```sh
npm install qi-runtime
```

That's all: the package carries its worker and ONNX Runtime's files, and needs no `onnxruntime-web`, no setup step
and no install scripts. Pages must be served over http(s) (not opened as `file://`), and run models on WebGPU
(Chrome, Edge and other Chromium browsers, Safari 26+) or, more slowly, the CPU (WebAssembly).

To work on the runtime itself, or to use its TypeScript source as the Quick Inference website does, see
[Using the source](#using-the-source).

## Quick start

The runtime is plain ES modules in `dist/`, with its worker and ONNX Runtime's files beside them, found relative to
`index.js`. Copy them where your site (or extension) serves static files:

```sh
npx qi-runtime copy-assets public/qi-runtime
```

```html
<script type="module">
  import { RuntimeClient, decodeWav, toMono, resample } from './qi-runtime/index.js';

  const client = new RuntimeClient();
  await client.load('whisper-tiny'); // downloads once; later loads read the saved files

  const wav = decodeWav(await (await fetch('speech.wav')).arrayBuffer());
  const audio = resample(toMono(wav.channels), wav.sampleRate); // 16 kHz mono
  const { result, cancel } = client.transcribe({ audio, language: 'en' }, (textSoFar) => console.log(textSoFar));
  console.log((await result).text);
</script>
```

With a bundler, `import { RuntimeClient } from 'qi-runtime'` works too. The client starts its worker from
`new URL('./runtime.worker.js', import.meta.url)`; if your bundler moves the client away from it, serve the copied
files and pass `new RuntimeClient({ workerUrl: '/qi-runtime/runtime.worker.js' })`.

### Setups

| Your app | What to do |
|---|---|
| No bundler (a static site, an extension) | `npx qi-runtime copy-assets <served folder>/qi-runtime`; import `./qi-runtime/index.js`. Re-run after upgrading. |
| Vite, webpack 5, esbuild, Rollup with the package | `import … from 'qi-runtime'`. They copy `runtime.worker.js` and `ort/` as assets through `new URL(…, import.meta.url)`; if yours doesn't (or Vite pre-bundles the package: add `optimizeDeps: { exclude: ['qi-runtime'] }`), copy the assets as above and pass `workerUrl`. |
| Vite with the TypeScript source (developing the runtime alongside, as the website does) | `plugins: [qiRuntime()]` from `qi-runtime/vite`, `onnxruntime-web@1.30.0` installed, and `"postinstall": "qi-runtime setup-ort"` (patches it and installs the runtime's ONNX Runtime build: needs GitHub once, then cached). |

The package needs no install scripts and no network beyond the models themselves.

Every model kind has a method on the client, and all of them are one call underneath, `run(task, request, onProgress)`:

| Model | Load | Request |
|---|---|---|
| chat | `client.load('qwen3-0.6b')` | `client.generate({ turns, options? }, onText)` = `run('chat.generate', …)` |
| text to speech | `client.load('kokoro-82m')` | `client.generateSpeech({ text, settings }, onAudio)` = `run('speech.generate', …)` |
| speech to text | `client.load('whisper-tiny')` | `client.transcribe({ audio, language }, onText)` = `run('speech.transcribe', …)` |
| image | `client.load('sdxs-512-dreamshaper')` | `client.generateImage({ prompt, settings }, onStep)` = `run('image.generate', …)` |

Each returns `{ result, cancel }` (a `TaskHandle`) and takes an optional progress callback.

### A chat reply

```js
const client = new RuntimeClient();
await client.load('smollm2-360m-instruct');
const reply = client.generate(
  { turns: [{ role: 'user', content: 'Name three colours.' }], options: { maxNewTokens: 200 } },
  (text) => output.append(text), // the reply, a piece at a time
);
stopButton.onclick = () => reply.cancel();
const { text, finishReason } = await reply.result; // 'stop', 'length', or 'cancelled' (the text so far)
```

`options` override the model's defaults, `findModel(id).generation` (`maxNewTokens`, `temperature`, `topP`,
`repetitionPenalty`, `repetitionWindow`, `contextTokens`, plus `seed` and `thinking`); leave it out to use them.
`turns` are `{ role: 'system' | 'user' | 'assistant', content }`.

### Progress, cancel and errors

```js
client.subscribe(() => {
  const { state, modelId, progress, error } = client.getStatus();
  // state: 'idle', then while loading 'checking' | 'waiting' | 'downloading' | 'reading' | 'verifying' | 'loading' |
  // 'validating' (progress says more), then 'ready' | 'generating' | 'stopping', or 'failed' (error says why)
  if (progress?.phase === 'downloading') bar.value = progress.loadedBytes / progress.totalBytes;
  label.textContent = state;
});
```

- **Cancel.** `cancel()` on a chat reply resolves its `result` with `finishReason: 'cancelled'` and the text so far.
  On the other tasks (images, speech, transcription) it rejects `result` with a `RuntimeError` whose code is
  `'cancelled'`. `client.cancelLoad()` stops a load.
- **Errors.** Failures are `RuntimeError`s with a `code` and `retryable`: `'download-failed'`, `'out-of-memory'`,
  `'incompatible-device'`, `'invalid-request'` (a malformed request, the field named), `'cancelled'` and others
  (`RuntimeErrorCode`). An unknown model id fails the load with the closest ids in the message.
- **Recovery.** If the worker crashes or the GPU is lost, the status says `needsRestart` and the next `load` starts a
  fresh worker.
- `client.getStorage()` reports what's saved, `client.unload()` frees the GPU, `client.deleteModel(id)` the storage.

### Models

The built-in models are in `CHAT_MODELS`, `SPEECH_MODELS`, `ASR_MODELS` and `IMAGE_MODELS` (each spec has `id`,
`name` and its settings), `modelIds()` lists every id and `findAnyModel(id)` finds one. Small ones to start with:

| Task | Id | Download |
|---|---|---|
| speech to text | `whisper-tiny` | 60 MB |
| chat | `smollm2-360m-instruct` | 390 MB |
| chat | `qwen3-0.6b` | 920 MB |
| text to speech | `kokoro-82m` | 320 MB |
| image | `sdxs-512-dreamshaper` | 890 MB |
| image (editing, LoRA) | `flux2-klein-4b` | 5 GB |

`client.check(id)` says whether a model fits this device before anything is downloaded.

### Notes

- Vite's production build prints ``new URL("ort.webgpu.min.mjs", import.meta.url) doesn't exist at build time``:
  expected. ONNX Runtime resolves that file at run time from the files copied beside the worker.
- ONNX Runtime logs warnings such as `VerifyEachNodeIsAssignedToAnEp` to the console when a model loads; they're
  informational.

### Your own models

A model whose files a built-in pipeline already runs (another size of Whisper, a fine-tune exported the same way, a
chat model in the ONNX Runtime GenAI format) is configuration only: register its spec.

```js
const client = new RuntimeClient({ models: [{ task: 'transcribe', spec: myWhisperSpec }] });
await client.load(myWhisperSpec.id);
```

Specs are checked when registered (`validateModel`); a mistake throws a `ModelSpecError` that names the field, e.g.
`spec.pipeline.encoder.graph.sha256: "abc" must be 64 lowercase hexadecimal characters`. Every file is pinned by
size and SHA-256 and checked after download. `tools/scaffold/model-spec.mjs` drafts a spec from a Hugging Face
repository, and [docs/recipes/add-a-model.md](docs/recipes/add-a-model.md) walks through it. Register models when the
client is created: the store deletes saved files that no known model uses when it starts (`removeUnlistedFiles`).

### Options

`new RuntimeClient(options)` (or the shared `getRuntimeClient(options)`):

- `models`: registrations, above.
- `database` (default `'qi-runtime'`) and `modelsFolder` (default `'qi-runtime-models'`): where the runtime keeps
  its records (IndexedDB) and the model files (the origin-private file system). The runtime only ever touches its
  own stores there. Two runtimes on one origin with different databases need different folders.
- `workerUrl`: the worker script, when it isn't next to the client module.
- `removeUnlistedFiles` (default `true`).
- `backgroundDownloads`: a service worker for downloads that continue in the background on Android Chrome
  (see `src/runtime/background-download.ts`).

Load and request objects take `pipelineOptions`, passed untouched to the pipeline that runs the model.

### Image models: LoRA, WebNN, editing

```ts
await client.load('flux2-klein-4b', {
  pipelineOptions: {
    loras: [{ name: 'pixel-art', data: file, strength: 0.8 }], // .safetensors: PEFT/diffusers, kohya or ComfyUI layout
    accelerator: 'webnn-gpu', // 'auto' (default: WebGPU) | 'webgpu' | 'webnn-gpu' | 'webnn-npu'
  },
});
client.generateImage({ prompt: 'the cat from image 1 on the sofa from image 2', settings, images: [cat, sofa] });
```

- **LoRA** (models with `lora: true`): each adapter layer becomes a low-rank branch beside the model's own layer as it
  loads, so it works on 4-bit layers too. A load reports how many layers each adapter matched (`LoadResult.adapters`);
  an adapter that matches none fails the load (`invalid-adapter`). Text-encoder layers and convolutions are skipped.
- **WebNN** runs the graphs through the browser's WebNN instead of WebGPU: on Windows that is Windows ML, which uses
  OpenVINO on Intel GPUs and NPUs (the only way a web page reaches OpenVINO). It runs only when chosen;
  `recommendsWebnn()` says where it's likely to help (Intel GPUs on Windows). WebNN compiles each graph for fixed
  sizes, so the first image at a size takes longer; graphs run in float32 there (Core ML accumulates a float16 graph
  in float16, which turns a UNet's output to noise), converted at the session's inputs and outputs. A graph WebNN
  can't compile runs on WebGPU instead. Backends may expand 4-bit weights to full precision: FLUX.2 klein on macOS
  ran out of memory on WebNN.
- **Editing** (models with `edit`, FLUX.2 klein): up to `edit.maxImages` reference images, encoded by the VAE and
  given to the transformer beside the new image, as diffusers' Flux2KleinPipeline does.

### Your application's data

Keep it in stores of your own: `defineDatabase(() => 'my-app', [{ name: 'notes', keyPath: 'id' }])` gives
`get`/`put`/`getAll`/… over IndexedDB. Databases are opened by store, so your stores can live in the runtime's
database or a separate one.

### Audio helpers

`encodeWav(samples, sampleRate)` (a WAV `Blob`; `encodeWavBytes` for bytes), `decodeWav(bytes)` (8/16/24/32-bit PCM
and float, any channels), `toMono`, `resample`, `startMicrophone` and `LiveTranscriber` (voice activity, partial and
final text from a microphone).

### Lower level

`qi-runtime/experimental` exports the engines (`AsrEngine`, `SpeechEngine`, `ImageEngine`, `OnnxWebGpuAdapter`),
tokenizers, audio features, the model store and ONNX Runtime (`loadOrt`). They may change in any release.

### Browser extensions

See [examples/chrome-extension](examples/chrome-extension): copy the assets into the extension, run the client in an
extension page (it needs a worker and the origin-private file system, which service workers don't give), and allow
WebAssembly in the extension's content security policy (`'wasm-unsafe-eval'`).

## Extending the runtime

[docs/recipes/](docs/recipes/README.md) says which change a new model needs (configuration, a new task on an
existing engine, a new pipeline, a new export, or new GPU kernels), where each goes, and the checks that prove it
works. [AGENTS.md](AGENTS.md) is the short version for coding agents.

### Built for extension, measured

We gave fresh coding agents (Claude Haiku) the same three tasks on this version and on the version before the
extensibility work (tag `baseline-extensibility`), each in a clean checkout, judged by hidden acceptance checks:

- **T1:** a page that transcribes WAV files with a built-in model (application only);
- **T2:** chat with a model that isn't built in but whose architecture the runtime runs;
- **T3:** add batched speech generation to the library itself.

Each version was tried twice per task: once with only its own documentation, and once with a guide written for the
test, of the same structure and depth for both versions. Equal guides separate what the code changes bought from
what the documentation bought.

| Instructions | Before | Now | Change |
|---|---|---|---|
| Each version's own docs | 509k tokens | 367k tokens | −28% |
| Equal guides for both | 490k tokens | 343k tokens | −30% |

Tokens are summed over T1–T3. Every run passed its acceptance checks except one (T1 with this version's docs: the
app's cancel returned before the library had stopped, a trap the earlier version had too, since fixed). What the
agents had to change in the runtime:

| Task | Before | Now |
|---|---|---|
| T1 existing model | nothing (application only) | nothing (application only) |
| T2 new model, known architecture | added run-time registration across 5–6 layers (135–198 lines) | nothing: a spec drafted by `tools/scaffold/model-spec.mjs`, registered by the app |
| T3 new capability | client, protocol, worker dispatcher and engine | task table and engine (plus tests), as the recipe says |

The results were identical before and after: same accuracy, same speed.

Caveats: one run per cell, so these are observations, not statistics; the agents were Claude Haiku. On T3 the
modified version's docs happened to name a batch task in an example, which may have helped. Full records, the frozen
spec and the checks are in [eval/](eval/results/SUMMARY.md).

## Using the source

The TypeScript source is importable by path (`qi-runtime/runtime/client`, …) through Vite. It's what the website
uses, so changes in both repositories can be developed together. Install `onnxruntime-web` 1.30.0 next to it, run
`qi-runtime setup-ort` from your postinstall, and add `qiRuntime()` from `qi-runtime/vite` to your Vite plugins (see
Setups). Upgrading from the
path-only API: [docs/migration.md](docs/migration.md).

## Development

```sh
npm install && npm run setup         # setup: patches and replaces the onnxruntime-web the tests use
npm test                             # unit and reference tests (vitest)
npm run typecheck
npm run build                        # dist/
node tools/smoke.mjs --model whisper-tiny   # load/run/cancel/unload/reload/crash/delete in Chrome
```

Some tests compare against files in the local model cache and are skipped when those aren't there.

## Layout

- `src/index.ts`, `src/experimental.ts`: the package's entry points.
- `src/catalogue/` the built-in models (pinned files with sizes and SHA-256), `registry.ts` and `validate.ts` for
  registered ones.
- `src/runtime/` the client (`client.ts`), the tasks (`tasks.ts`), the worker (`worker/`), and the engines: `onnx/`
  (chat: ONNX Runtime adapter, load-time graph rewrites, expert streaming), `image/`, `speech/`, `asr/`.
- `src/recommend/`, `src/device/` memory budgets and which models suit this device.
- `src/tokenizer/` tokenizers and chat templates; `src/store/` downloading, checking and storing model files.
- `src/audio/` WAV files.
- `tools/export/` exporters for our ONNX conversions (published under huggingface.co/danyalmalik);
  `tools/reference/` reference outputs and the local model cache; `tools/scaffold/`, `tools/smoke.mjs`,
  `tools/browser/` for extending and checking; `tools/build.mjs` the package build.
- `eval/` an evaluation of the extension workflow (see eval/SPEC.md).

## ONNX Runtime

The runtime uses ONNX Runtime Web 1.30 with a few patches of ours (faster kernels), built from
https://github.com/mdanyalmalik/onnxruntime-web-kernels. `tools/ort/install.mjs` downloads the release pinned in
`tools/ort/release.json` over the npm package's WebGPU binaries, checking each file's SHA-256 (`QI_STOCK_ORT=1` keeps
npm's); `tools/patch-ort.mjs` lets the WebGPU execution provider take more of its native options. The package build
copies these exact files into `dist/ort/` (checked again, listed in `dist/ort/manifest.json`).

## Licence

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, change and share it for any
noncommercial purpose. Commercial use needs a separate licence: ask the author. Third-party code keeps its own licence
(ONNX Runtime Web: MIT). Models are not part of this repository; each comes from its own repository under its own
licence.
