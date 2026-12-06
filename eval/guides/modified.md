# qi-runtime guide (this checkout: branch `extensibility`)

A guide for working with this version of qi-runtime: what it is, where things are, and how to make the usual
changes. Written for the evaluation; a guide of the same structure and depth exists for the other version.

## What it is and how an application uses it

qi-runtime downloads, verifies, stores and runs ONNX models in the browser (WebGPU, or the CPU), in a worker. It is
published as a package (`npm run pack:tarball` writes `qi-runtime-<version>.tgz`) whose `dist/` is plain ES modules
with the worker and ONNX Runtime's files beside them; no bundler or Vite configuration is needed:

```ts
import { RuntimeClient } from 'qi-runtime'; // or './qi-runtime/index.js' after `npx qi-runtime copy-assets <dir>`
const client = new RuntimeClient();
await client.load('whisper-tiny');
const { result, cancel } = client.transcribe({ audio, language: 'en' }, (textSoFar) => {});
```

To use it from an application:

1. Install the tarball (`npm install path/to/qi-runtime-0.0.0.tgz`).
2. Without a bundler: `npx qi-runtime copy-assets public/qi-runtime` and import `./qi-runtime/index.js`. With a
   bundler: `import … from 'qi-runtime'`; the client starts `new URL('./runtime.worker.js', import.meta.url)`, so if
   the bundler moves the client, serve the copied files and pass `workerUrl`.
3. ONNX Runtime's files (`dist/ort/`) are found next to the module that loads them; `dist/ort/manifest.json` lists
   them with SHA-256.

The TypeScript source can still be imported by path through Vite (`qi-runtime/runtime/client`), with the setup the
README describes; the package needs none of it. The package build has development features off.

## Layout

- `src/index.ts` (stable API) and `src/experimental.ts` (engines, tokenizers, ONNX Runtime): the package's entry
  points.
- `src/catalogue/` the built-in models: `models.ts` (chat), `speech-models.ts`, `asr-models.ts` (speech
  recognition), `image-models.ts`. `registry.ts` keeps models registered at run time; `validate.ts` checks them.
- `src/runtime/client.ts` the page's handle (`RuntimeClient`, `getRuntimeClient(options)`); `options.ts` its
  options; `tasks.ts` the requests a loaded model serves; `worker/protocol.ts` the messages;
  `worker/runtime.worker.ts` the worker (loads, storage, dispatch); `worker/task-handlers.ts` which engine serves each
  task.
- Engines: chat `src/runtime/onnx/onnx-adapter.ts`; speech `speech/speech-engine.ts`; speech recognition
  `asr/asr-engine.ts`; image `image/image-engine.ts`.
- `src/store/` `model-store.ts` (files in the origin-private file system), `db.ts` (the runtime's own IndexedDB
  stores, and `defineDatabase` for an application's), `fetch-artifact.ts` (downloads with resume and retries).
- `src/audio/wav.ts` WAV encoding and decoding; `src/tokenizer/`, `src/device/`, `src/recommend/`.
- `tools/smoke.mjs`, `tools/browser/` browser checks; `tools/scaffold/` starting points; `tools/build.mjs` the
  package build; `tools/export/` Python exporters.

## Where models are defined

Built-in models are in the catalogue files and their lists (`ALL_MODELS`, `ALL_SPEECH_MODELS`, `ALL_ASR_MODELS`,
`ALL_IMAGE_MODELS`). An application adds its own at run time without changing the runtime:

```ts
new RuntimeClient({ models: [{ task: 'chat' | 'speech' | 'transcribe' | 'image', spec }] });
```

`validateModel` checks each one first (pipeline kinds the runtime runs, required parts, every file's path, size and
SHA-256 format) and throws a `ModelSpecError` naming each bad field. The client sends registrations to every worker it
starts; the catalogues' `find…` functions see them; downloads, storage and recovery work as for built-in models.
Register at construction: the model store deletes saved files no known model uses when it starts.

A spec for a model a built-in pipeline already runs has the shape of the closest built-in spec (`ModelSpec`,
`SpeechModelSpec`, `AsrModelSpec`, `ImageModelSpec`). `node tools/scaffold/model-spec.mjs --like <built-in id>
--repo <owner/name>` drafts it: pins the commit, fills every file's size and SHA-256 from the Hugging Face API, copies
the rest, validates, and lists what to check (settings copied from the built-in model).

## How requests travel

Every request goes the same way: `client.run(task, request, onProgress)` → protocol message `{ kind: 'run', task,
request }` → the worker's `runTask()` (checks the task's engine has the loaded model and nothing else runs, marks the
status `generating`, routes Cancel to that engine) → the task's handler in `worker/task-handlers.ts` → the engine
method. Progress comes back as `{ kind: 'task-progress' }` to the request's callback. The tasks and their request,
progress and result types are one table, `RuntimeTasks` in `tasks.ts`: `'chat.generate'`, `'image.generate'`,
`'speech.generate'`, `'speech.transcribe'`, `'chat.count-tokens'`. The client methods `generate`, `generateImage`,
`generateSpeech` and `transcribe` are `run` with their task's name.

Loads go `client.load(id, { options })` → `load` message → `load()`/`doLoad()` → `loadImage`/`loadSpeech`/`loadAsr`/
`loadArtifact` → `engine.load(model, files, processor, options)`; the engine keeps the options as `loadOptions`.

## How to test

- `npm test` (vitest; reference tests compare against fixtures from independent implementations; never edit their
  expected values), `npm run typecheck`, `npm run build`.
- `node tools/smoke.mjs --model <id>` or `--spec <registration.json>`: in Chrome with the built package and a local
  mirror of huggingface.co: load, the model's request with an output check, its other tasks, cancel within 3 s,
  unload, reload from storage with nothing downloaded, a simulated worker crash and recovery, deleting the files, and
  no console errors. `tools/browser/` (Chrome driver, mirror, static server) is reusable for checks of your own.

## How to add a model

1. `node tools/scaffold/model-spec.mjs --like <closest built-in> --repo <owner/name> --id <id> --out spec.json`.
2. Fix what it lists (settings from the model's config, prompt format, licence).
3. Register it in the application (`models: [registration]`), or add it to a catalogue file's list to ship it built in.
4. `node tools/smoke.mjs --spec spec.json`; check outputs against the reference implementation.

## How to add a request option or a new kind of request

- An option one pipeline reads: put it in the request's `pipelineOptions` (every request type has it) or a load's
  `options` (`client.load(id, { options })`); the engine reads it. No type or transport change.
- A new kind of request (a task): its types in `RuntimeTasks` (`tasks.ts`), a handler in `TASK_HANDLERS`
  (`worker/task-handlers.ts`: engine, busy message, the call), and the engine method. Nothing in the client, the
  protocol or the dispatcher changes. Optionally a typed client method that calls `run`. Test: the handler table test
  (`task-handlers.test.ts`) and a check in `tools/smoke/page.js` `extraTasks()`. `node tools/scaffold/new.mjs task
  <name> <engine>` prints the edits.

## How to add a pipeline (a new architecture)

1. A member of the pipeline union in the catalogue file (`AsrPipeline`, `SpeechPipeline`, `ImagePipeline`) with its
   files and settings, and a built-in spec using it (validation learns pipeline kinds and their required parts from the
   built-ins).
2. Pre- and post-processing as pure functions with unit tests against the reference implementation's values.
3. The engine: load the graphs for the new `kind` and run them (`asr-engine.ts` chooses a window function by kind;
   `speech-engine.ts` switches on `pipeline.kind`). `node tools/scaffold/new.mjs pipeline <engine> <kind>` writes the
   module and test stubs and prints where the edits go.
4. If the files don't exist: an exporter in `tools/export/` (`node tools/scaffold/new.mjs export <family>`;
   `export` and `check` commands, `check` comparing ONNX Runtime's CPU against transformers), quantization with
   `tools/export/quantize_int4.py`, an upload, and the spec.
5. If ONNX Runtime Web lacks an operator: rewrite it at export time, or add a kernel in the onnxruntime-web-kernels
   repository and update `tools/ort/release.json`.
