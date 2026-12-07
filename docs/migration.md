# Migrating to the extensible runtime

For code written against qi-runtime up to `c6c2866` (tag `baseline-extensibility`), which was used only by importing
TypeScript source by path through Vite. The public client methods keep their signatures: `load`, `generate`,
`generateImage`, `generateSpeech`, `transcribe`, `unload`, `check`, `deleteModel`, `getStatus`, `getStorage`,
`subscribe`, `restart`… What changes is below, most important first.

## 1. Pass your storage names, or your users download every model again

The runtime no longer assumes it belongs to the Quick Inference website. Its defaults are now the database
`'qi-runtime'` and the OPFS folder `'qi-runtime-models'` (they were `'quick-inf'` and `'models'`). An application that
already has users with saved models keeps them by passing the old names:

```ts
getRuntimeClient({ database: 'quick-inf', modelsFolder: 'models' });
```

Do this in one module that every page uses (the website's `src/runtime-client.ts`): pages that create the client
with different names on one origin each see the other's files as unused. Nothing is moved or deleted when you switch;
under new names the old files simply stay until the browser's storage is cleared.

## 2. Application data moves out of the runtime's database module

`qi-runtime/store/db` now has only the runtime's stores (`artifacts`, `runs`, `deviceTests`). The chat, image and
speech stores and their helpers (`dbDeleteSession`, `dbReadChats`, `dbImportChats`, `sessionRange`, and
`dbGet`/`dbPut`… on those stores) are gone from it. Define your stores with `defineDatabase`:

```ts
import { defineDatabase } from 'qi-runtime/store/db';
export const appDb = defineDatabase(() => 'quick-inf', [
  { name: 'sessions', keyPath: 'id' },
  { name: 'messages', keyPath: 'id', indexes: [{ name: 'bySession', keyPath: ['sessionId', 'seq'] }] },
]);
```

Databases are opened by store now, not by a version number both sides had to agree on: a database created by the
old code (version 6, all stores) opens unchanged; each side adds only stores it's missing. The website's
`src/store/app-db.ts` is the full version, with the transactions that span stores.

## 3. Background downloads are opt-in

They need a service worker the application serves. Pass it:
`backgroundDownloads: { serviceWorkerUrl: `${base}background-download-sw.js`, scope: base, iconUrl }`.

## 4. Code that talks to the worker directly

The per-kind messages are replaced by one: `{ kind: 'run', task, request }`, with progress as
`{ kind: 'task-progress', progress }` (it was `generate`/`generate-image`/`generate-speech`/`transcribe` and
`delta`/`image-progress`/`speech-progress`/`transcription-progress`). The first message to every worker is now
`{ kind: 'configure', config }`. Only forks that added messages are affected; a new request is now a task
(docs/recipes/add-a-task.md). For example, the fork's batched speech generation (`generateSpeechBatch`, a
`generate-speech-batch` message, its progress event and a dispatcher case) becomes one entry in `tasks.ts`, one
handler and the engine method; `load(id, { batch: true })` becomes `load(id, { pipelineOptions: { batch: true } })`, read by
the engine from `loadOptions`.

## 5. Smaller changes

- `RuntimeErrorCode` has two more codes, `'unknown-task'` and `'invalid-model-spec'`: exhaustive maps over it (an
  error-text table) need entries.
- `encodeWav` is in the runtime (`qi-runtime/audio/wav`, or `qi-runtime`), the same signature, also taking a single
  `Float32Array`; `decodeWav` and `toMono` are new.
- `deleteModel` resolves after `getStorage()` reflects the deletion.
- `import.meta.env.DEV` reads moved to `src/config/env.ts`. Under Vite nothing changes; the package build turns
  development features off.
- `GenerationRequest`, `SpeechGenerationRequest`, `ImageGenerationRequest` and `TranscriptionRequest` take an
  optional `pipelineOptions`.
- npm: the repository's own setup is `npm run setup` (no install scripts, so installing the package runs nothing); `onnxruntime-web` is an optional
  peer dependency (needed only by source consumers; the package carries its own copy).

## 6. Using the package instead of the source

```ts
import { RuntimeClient, encodeWav } from 'qi-runtime'; // was 'qi-runtime/runtime/client', 'qi-runtime/audio/wav'
```

No Vite configuration, no `patch-ort`/`install` postinstall, no `onnxruntime-web` dependency: `dist/` carries ONNX
Runtime's files. Source imports by path keep working for applications developed alongside the runtime.

## 7. Since the first extensible version

- Vite applications using the source: replace the hand-written settings with `plugins: [qiRuntime()]` from
  `qi-runtime/vite`, and the two postinstall scripts with `qi-runtime setup-ort`.
- `unload()` and `load()` right after a Cancel now wait (up to 10 s) for the request to stop instead of failing
  with `busy`; code that retried on `busy` can drop the retry.
- A worker that stops answering while requests are pending (GPU runs only) is treated as crashed after about 50 s
  (`runtime-crashed`), not 300 s; a `load()` caught by that is retried once in a fresh worker.
- Speech recognition of audio longer than 30 s cuts it in pauses rather than every 30 s exactly, so transcripts of
  long audio can differ slightly from before (usually fewer split words).

## 8. Before the first npm release (0.1.0)

- `load(id, { options })` is `load(id, { pipelineOptions })` (type `LoadOptions`; image models take
  `ImageLoadOptions`: `loras`, `accelerator`). `LORA_OPTION` and `ACCELERATOR_OPTION` are no longer exported.
- `generateImage`, `generateSpeech` and `transcribe` return a `TaskHandle` like `generate` and `run`, and their
  progress callbacks are optional (so is `generate`'s `onDelta`).
- `unload()` and `deleteModel()` resolve to `undefined` (they resolved to `null`).
- `RuntimeOptions.models` and `registerModels` take `ModelRegistration[]` (still validated at run time).
- `runsInApp` is `isRunnable`, `defaultSettings` is `defaultImageSettings`. The package's `IMAGE_MODELS` lists only
  models that run (the source's catalogue still includes previews; `RUNNABLE_IMAGE_MODELS` there).
- Not in the published types any more (the website's own tools, still in the source): `streamingPlanner`,
  `getCrashes`, `dismissCrashes`, `onMeasurement` and `Measurement`, `runDeviceTest`, `runMemoryCheck`,
  `debugScore`, `debugFault`, `forgetLastReply`, and `load`'s `artifact`.
