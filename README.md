# qi-runtime

The browser runtime behind [Quick Inference](https://github.com/mdanyalmalik/quick-inf): downloading, storing and
running language, image and speech models in web pages with WebGPU (or the CPU), in a worker.

Work in progress: split out of the Quick Inference app, which is still its only user. The aim is a library others can
use in their own websites and extensions; until then the API is the app's internal one and may change at any time.

## Using it

qi-runtime is TypeScript source, consumed through Vite (it uses `import.meta.env`, `?url` imports and a module
worker). Import modules by path, e.g. `qi-runtime/runtime/client`. `onnxruntime-web` 1.30.0 is a peer dependency: after
installing, run `node node_modules/qi-runtime/tools/patch-ort.mjs` and `node node_modules/qi-runtime/tools/ort/install.mjs`
(e.g. from your postinstall) to patch it and install our ONNX Runtime build (below). In Vite, exclude `qi-runtime` from
`optimizeDeps` and dedupe `onnxruntime-web`.

## Development

```sh
npm install        # also patches and replaces the onnxruntime-web the tests use
npm test           # unit and reference tests (vitest)
npm run typecheck
```

Some tests compare against files in the local model cache and are skipped when those aren't there.

## Layout

- `src/catalogue/` the models: pinned files with sizes and SHA-256, prompt formats, quality notes.
- `src/runtime/` loading and running models in a worker: `onnx/` (ONNX Runtime adapter, load-time graph rewrites in
  `external-weights.ts`, expert streaming), `image/` (diffusion pipelines), `speech/`, sampling and context handling.
- `src/recommend/`, `src/device/` memory budgets and which models suit this device.
- `src/tokenizer/` tokenizers and chat templates; `src/store/` downloading, checking and storing model files.
- `tools/export/` exporters for our own ONNX conversions (published under huggingface.co/danyalmalik);
  `tools/reference/` reference outputs and the local model cache (`fetch_model.py`, `cache_model.py`).

## ONNX Runtime

The runtime uses ONNX Runtime Web 1.30 with a few patches of ours (faster kernels), built from
https://github.com/mdanyalmalik/onnxruntime-web-kernels. `tools/ort/install.mjs` downloads the release pinned in
`tools/ort/release.json` over the npm package's WebGPU binaries, checking each file's SHA-256 (`QI_STOCK_ORT=1` keeps
npm's); `tools/patch-ort.mjs` lets the WebGPU execution provider take more of its native options.

## Licence

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE): you may use, change and share it for any
noncommercial purpose. Commercial use needs a separate licence: ask the author. Third-party code keeps its own licence
(ONNX Runtime Web: MIT). Models are not part of this repository; each comes from its own repository under its own
licence.
