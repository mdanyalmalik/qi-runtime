# qi-runtime guide (this checkout: `baseline-extensibility`)

A guide for working with this version of qi-runtime: what it is, where things are, and how to make the usual
changes. Written for the evaluation; a guide of the same structure and depth exists for the other version.

## What it is and how an application uses it

qi-runtime downloads, verifies, stores and runs ONNX models in the browser (WebGPU, or the CPU), in a worker. It is
TypeScript source, consumed through Vite; there is no build step and no package entry point. Applications import
modules by path:

```ts
import { getRuntimeClient } from 'qi-runtime/runtime/client';
const client = getRuntimeClient();
await client.load('whisper-tiny');
const { result, cancel } = client.transcribe({ audio, language: 'en' }, (textSoFar) => {});
```

To use it from an application:

1. Depend on it (a `file:` or `git+https:` dependency) and on `onnxruntime-web` 1.30.0 (a peer dependency).
2. After installing, run `node node_modules/qi-runtime/tools/patch-ort.mjs` and
   `node node_modules/qi-runtime/tools/ort/install.mjs` (e.g. from the application's `postinstall`): they patch
   `onnxruntime-web` and replace its WebGPU binaries with the runtime's own build (downloaded from GitHub, checked by
   SHA-256).
3. In `vite.config.ts`: `optimizeDeps: { exclude: ['qi-runtime'] }`, `resolve: { dedupe: ['onnxruntime-web'] }`,
   `worker: { format: 'es' }`, and if the runtime is a symlink outside the project, `server.fs.allow` it. The
   Quick Inference website's config also aliases `onnxruntime-web/(webgpu|jspi|wasm)` to the `.min.mjs` builds that
   load their WebAssembly glue from a URL (`resolve.alias`), which `src/runtime/onnx/ort-env.ts` relies on.
4. The client starts its worker with `new Worker(new URL('./worker/runtime.worker.ts', import.meta.url))` and ONNX
   Runtime's files come from `?url` imports in `ort-env.ts`; Vite handles both.

`import.meta.env.DEV` turns on development features: model files are then fetched from the dev server's
`/__models/` path (the website's Vite plugin serves a local cache there and redirects to Hugging Face otherwise), and
debug requests work. A consumer app's own dev server has no `/__models/` route unless it adds one, so in development
builds model downloads go to the page's origin.

## Layout

- `src/catalogue/` the models: `models.ts` (chat), `speech-models.ts`, `asr-models.ts` (speech recognition),
  `image-models.ts`. Each model is a spec: pinned repository and commit, every file with size and SHA-256, and the
  settings its pipeline needs. `index.ts` finds a model of any kind (`findAnyModel`).
- `src/runtime/client.ts` the page's handle (`RuntimeClient`, `getRuntimeClient()`); `worker/protocol.ts` the
  messages; `worker/runtime.worker.ts` the worker: loads, storage, requests.
- Engines: chat `src/runtime/onnx/onnx-adapter.ts`; speech `speech/speech-engine.ts`; speech recognition
  `asr/asr-engine.ts` (+ `features.ts`, `piece-decoder.ts`, `microphone.ts`, `live-transcriber.ts`); image
  `image/image-engine.ts`.
- `src/store/` `model-store.ts` (files in the origin-private file system, records in IndexedDB), `db.ts` (the
  IndexedDB schema: the website's chat, image and speech stores and the runtime's, in one database `quick-inf`
  with numbered upgrades), `fetch-artifact.ts` (downloads with resume and retries).
- `src/tokenizer/` tokenizers and chat prompt formats; `src/device/`, `src/recommend/` device probing and budgets.
- `tools/export/` Python exporters; `tools/reference/` reference outputs and the local model cache.

## Where models are defined

Only in the catalogue files. The worker builds its list of stored models from the catalogues when it starts
(`STORED` in `runtime.worker.ts`), and the model store deletes saved files that no catalogue model uses. There is no
way to add a model at run time: a new model is a new entry in a catalogue file and its list (`ALL_MODELS`,
`ALL_SPEECH_MODELS`, `ALL_ASR_MODELS`, `ALL_IMAGE_MODELS`), then `catalogue`, `SPEECH_MODELS`, `ASR_MODELS`,
`IMAGE_MODELS` (filtered by `devOnly`) and the `find…` functions see it.

A spec for a model a built-in pipeline already runs is a copy of the closest built-in spec with its own id, name,
`source` (repository and commit) and files (path, `sizeBytes`, `sha256`; the Hugging Face API gives LFS files'
SHA-256 as `lfs.oid` in `https://huggingface.co/api/models/<repo>/tree/<commit>?recursive=1`), and its settings
(layers, heads, prompt format…) from the repository's config. Types: `ModelSpec`, `SpeechModelSpec`,
`AsrModelSpec`, `ImageModelSpec`.

## How requests travel

Each kind of request has its own path through four places:

1. `client.ts`: a method (`generate`, `generateImage`, `generateSpeech`, `transcribe`) that registers a pending
   request with its progress callback (`onDelta`, `onImageProgress`, `onSpeechProgress`, `onTranscriptionProgress` in
   `Pending`) and posts a message.
2. `worker/protocol.ts`: the message (`WorkerRequest`: `generate`, `generate-image`, `generate-speech`,
   `transcribe`), its result type (`WorkerResults`) and its progress event (`WorkerEvent`: `delta`,
   `image-progress`, `speech-progress`, `transcription-progress`).
3. `runtime.worker.ts`: a case in `handle()` and a function (`generate`, `generateImage`, `generateSpeech`,
   `transcribe`) that checks the model is loaded and nothing else runs, marks the status `generating`, calls the
   engine and posts progress events; `cancel` calls every engine's `cancel()`.
4. The engine method.

The client's `onEvent` routes each progress event kind to its callback. Loads go `client.load` → `load` message →
`load()`/`doLoad()` in the worker → `loadImage`/`loadSpeech`/`loadAsr`/`loadArtifact` → `engine.load(model, files,
processor)`.

## How to test

- `npm test` (vitest; reference tests compare against fixtures from independent implementations), `npm run
  typecheck`.
- In a browser: an application page (the website's dev server, or your own Vite app) that calls the client. The
  website (github.com/mdanyalmalik/quick-inf) has diagnostic pages (`asr-bench.html`, `speech-bench.html`) and, in
  development, `window.__quickInf.client` and `__quickInf.fault('worker-crash' | 'device-lost' | …)` to simulate
  failures. Headless Chrome with `--enable-unsafe-webgpu` runs WebGPU.

## How to add a model

1. Copy the closest built-in spec of the same pipeline in its catalogue file; set id, name, `source` (pin the commit),
   every file's path, size and SHA-256, and the settings from the model's config.
2. Add it to the catalogue's list.
3. `npm test` (the catalogue tests check every spec's shape), then load it in a page and run a request.

## How to add a request option or a new kind of request

- An option one pipeline reads: add a field to the request type (`SpeechGenerationRequest`,
  `TranscriptionRequest`…, defined next to their engines); requests are copied to the worker whole, so the engine
  sees it. A load option needs the `load` message, `client.load`, `load()`/`doLoad()` and the `load…` function to
  carry it to the engine.
- A new kind of request: all four places of "How requests travel" — the client method and its `Pending` callback,
  the protocol message, result and event, the worker's `handle()` case and function, and the engine method.

## How to add a pipeline (a new architecture)

1. A member of the pipeline union in the catalogue file (`AsrPipeline`, `SpeechPipeline`, `ImagePipeline`) with its
   files and settings, and a spec using it.
2. Pre- and post-processing as pure functions with unit tests against the reference implementation's values.
3. The engine: load the graphs for the new `kind` and run them (`asr-engine.ts` chooses a window function by kind;
   `speech-engine.ts` switches on `pipeline.kind`).
4. If the files don't exist: an exporter in `tools/export/` (`export` and `check` commands; `check` compares ONNX
   Runtime's CPU against transformers), quantization with `tools/export/quantize_int4.py`, an upload, and the spec.
5. If ONNX Runtime Web lacks an operator: rewrite it at export time, or add a kernel in the onnxruntime-web-kernels
   repository and update `tools/ort/release.json`.
