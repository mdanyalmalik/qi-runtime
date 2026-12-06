# Add a model (configuration only)

For a model whose ONNX files a built-in pipeline already runs. Nothing in the runtime changes: you write a spec,
the application registers it, and the runtime downloads, checks, saves and runs it like a built-in model.

## Extension points

- The application: `new RuntimeClient({ models: [{ task, spec }] })`. `task` is `'chat'`, `'speech'`,
  `'transcribe'` or `'image'`; `spec` has the shape of that task's built-in specs (`ModelSpec`, `SpeechModelSpec`,
  `AsrModelSpec`, `ImageModelSpec`, exported types).
- Or, to ship it with the runtime: add the spec to the catalogue file (`src/catalogue/models.ts`,
  `speech-models.ts`, `asr-models.ts`, `image-models.ts`) and its list (`ALL_MODELS`…).

## Steps

1. Pick the closest built-in model of the same pipeline (`findAnyModel(id).spec.pipeline.kind`, or for chat the same
   architecture family and prompt format).
2. Draft the spec:

   ```sh
   node tools/scaffold/model-spec.mjs --like whisper-tiny --repo owner/My-Whisper-ONNX --id my-whisper \
     --name "My Whisper" --out my-whisper.json
   ```

   It pins the repository's current commit, fills every file's size and SHA-256 from the Hugging Face API, copies
   everything else from the built-in model, checks the result, and prints what still needs a human. If the
   repository names files differently, map them: `--map encoder/model.onnx=onnx/encoder_model_q4.onnx`.
3. Fix what it lists:
   - pipeline settings (layers, heads, mel bins, sample rate…) from the repository's `config.json`;
   - chat: `promptFormat` (from the chat template; `PROMPT_FORMAT_KINDS` lists the formats), `generation` (from
     `generation_config.json`), `architecture.parameterCount`, and each artifact's `largestTensorBytes` and
     `computeOps` (only used for speed and memory estimates: the embedding table's bytes, and roughly the graph's node
     count);
   - `license`, `publisher`, `summary`.
4. Check it: `validateModel(registration)` (or the scaffold's output) must accept it.

## Acceptance checks

```sh
node tools/smoke.mjs --spec my-whisper.json
```

All steps must pass. Then check the output is *right*, not just present: compare a few outputs against the model's
reference implementation (e.g. transformers' `generate` on the same input). For speech recognition the website's
`asr-bench.html` measures the word error rate.

## Errors you may see

- `ModelSpecError … spec.pipeline.kind: expected one of …`: the runtime doesn't run that pipeline. Not configuration:
  see add-a-pipeline.md.
- `… is a built-in model's id`: pick another id.
- `integrity-mismatch` when loading: a size or SHA-256 doesn't match the file; the scaffold's values come from the
  pinned commit, so check the commit and the path mapping.
- `validation-failed` / wrong output: a setting copied from the built-in model doesn't fit this one.

## Example

`my-whisper-base`: Whisper Base registered from danyalmalik/Whisper-Base-ONNX-WebGPU with
`--like whisper-tiny`, after setting `layers: 6, heads: 8` (the scaffold flagged them), passes `tools/smoke.mjs`.
