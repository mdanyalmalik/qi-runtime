# Working on qi-runtime (for coding agents)

qi-runtime runs ONNX models in the browser: a client on the page (`src/runtime/client.ts`) and a worker
(`src/runtime/worker/runtime.worker.ts`) that downloads, verifies, stores and runs them with ONNX Runtime Web
(our patched build). Read README.md for the public API.

## First decide what kind of change it is

| You want to… | Kind | Where | Recipe |
|---|---|---|---|
| run a model whose files a built-in pipeline already runs (same architecture and export layout) | configuration | a spec, registered by the app (no runtime change), or added to a catalogue file | [add-a-model](docs/recipes/add-a-model.md) |
| offer a new kind of request to an engine that exists (a new option, batching, scoring) | task | `src/runtime/tasks.ts`, `src/runtime/worker/task-handlers.ts`, the engine | [add-a-task](docs/recipes/add-a-task.md) |
| run a new architecture (graphs wired differently, new pre/post-processing) | pipeline | the catalogue's pipeline type, the engine, an exporter | [add-a-pipeline](docs/recipes/add-a-pipeline.md) |
| convert a model's weights to ONNX for the browser | export | `tools/export/` | [add-an-export](docs/recipes/add-an-export.md) |
| an operator ONNX Runtime Web lacks or runs slowly on WebGPU | kernel | the ort-kernel repository, then `tools/ort/release.json` | [add-a-pipeline § kernels](docs/recipes/add-a-pipeline.md#when-onnx-runtime-is-the-problem) |

Configuration never needs code. If `validateModel` rejects a spec because the pipeline `kind` is unknown, it's a new
pipeline, not a configuration mistake.

## Map

- Models: `src/catalogue/{models,speech-models,asr-models,image-models}.ts` (built-in, pinned), `registry.ts`
  (registered at run time), `validate.ts` (checks for both; required pipeline parts come from the built-ins).
- Requests: `src/runtime/tasks.ts` (types, one table) → `client.run()` → protocol `'run'` → worker `runTask()` →
  `worker/task-handlers.ts` → the engine. Progress comes back as `'task-progress'`. Nothing per task in the
  client, the protocol or the dispatcher.
- Loading: `runtime.worker.ts` (`doLoad` → `loadSpeech`/`loadAsr`/`loadImage`/`loadArtifact`) → `engine.load(model,
  files, processor, options)`.
- Engines: chat `src/runtime/onnx/onnx-adapter.ts`; speech `speech/speech-engine.ts` (switch on `pipeline.kind`);
  speech recognition `asr/asr-engine.ts`; image `image/image-engine.ts`.
- Storage: `src/store/model-store.ts` (OPFS files, records in the runtime's IndexedDB stores, `db.ts`).
- Public surface: `src/index.ts` (stable) and `src/experimental.ts`. Anything exported from index.ts is a promise.

## Commands (run from the repository root)

```sh
npm install && npm run setup   # once: dependencies, and the patched onnxruntime-web the tests use
npm test                    # all unit and reference tests; must pass before you finish
npm run typecheck
npm run build               # dist/ (also checks the ONNX Runtime files)
node tools/smoke.mjs --model <id> | --spec <file.json>   # the browser acceptance check (Chrome, local HF mirror)
node tools/scaffold/model-spec.mjs --like <built-in id> --repo <owner/name>   # draft a spec
```

`tools/smoke.mjs` needs Google Chrome; it serves model files through a local mirror of huggingface.co (files are
fetched once into `eval/.cache/hf/`).

## Rules

- Never change an expected value (a fixture, a reference output, a hash) to make a test pass. Reference outputs come
  from an independent implementation (transformers, ONNX Runtime in Python, Python's `wave`); if yours disagrees,
  yours is wrong until shown otherwise.
- Every file a model uses is pinned: repository, commit, path, size, SHA-256. Never use a branch name in a built-in
  spec.
- Keep the client, the protocol and the worker's dispatcher free of per-task code: a new request is a task.
- Application data never goes in the runtime's stores (`artifacts`, `runs`, `deviceTests`).
- `src/index.ts` changes are API changes: add, don't break. Engines and other internals go in `experimental.ts`.
- Memory: exports and browser checks of large models are heavy. Run one at a time.
- No device-specific details (machine names, GPU models) in code, comments or commit messages.
