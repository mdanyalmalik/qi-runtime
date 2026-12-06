# Add a pipeline (a new architecture)

When the model's graphs, their inputs and outputs, or the processing around them differ from every built-in model of
its kind. A pipeline is a `kind` in the catalogue's pipeline union plus the engine code that runs it. Speech
recognition, speech and image engines each switch on `pipeline.kind`; chat models share one adapter (a new chat
architecture is usually a new export of a known layout plus a prompt format, see the end).

## Extension points (speech recognition as the example; speech and image are the same shape)

1. **Catalogue type**: `src/catalogue/asr-models.ts`: add a member to `AsrPipeline` with `kind`, every file the
   pipeline needs (`{ graph: ArtifactFile; data?: ArtifactFile[] }` per graph, tokenizer, configs) and the numbers
   the engine needs (layers, heads, …). Document each field: it's what someone registering a model of this kind
   fills in.
2. **A built-in spec** of the new kind in the same file (it can be `devOnly: true` until its files are uploaded).
   The spec validator learns the kind and its required parts from the built-ins (`validate.ts`): without one, nobody
   can register a model of this kind.
3. **Pre- and post-processing** in its own module, pure functions where possible (`asr/features.ts`,
   `asr/piece-decoder.ts`, `speech/*-text.ts`), each with a unit test against fixtures written by the reference
   implementation (`tools/reference/make_asr_fixtures.py` shows how).
4. **The engine**: `asr/asr-engine.ts` `load()` (which graphs run on the GPU, which outputs stay there) and the
   per-window decode function selected in `transcribe()`. Check `this.cancelRequested` between steps. Speech:
   `speech/speech-engine.ts` (`case '<kind>'`); image: `image/image-engine.ts`.
5. **Nothing else**: the worker loads every file the spec names (`asrModelFiles` walks the pipeline object), the
   store pins and saves them, and the tasks already exist. If the new architecture needs a new *kind of request*,
   that's also a task: add-a-task.md.

## Acceptance checks

- Unit tests for the new processing against fixtures from the reference implementation (never hand-edited).
- The exporter's `check` (add-an-export.md): the ONNX graphs on ONNX Runtime's CPU in Python against transformers,
  on a fixed evaluation set, e.g. word error rate within ~0.5 points and few differing transcripts.
- `node tools/smoke.mjs --model <the new built-in id>` passes every step.
- Browser accuracy on the same evaluation set (speech recognition: the website's `asr-bench.html?model=<id>`),
  matching the Python check within noise.
- `npm test`, `npm run typecheck`.

## Chat architectures

The chat adapter (`onnx/onnx-adapter.ts`) runs decoder-only models exported in the ONNX Runtime GenAI layout
(`input_ids`, `attention_mask`, `past_key_values.*` in, `logits`, `present.*` out), reading the cache layout from the
graph. A new family usually needs: its name in `ModelArchitecture['family']`, a prompt format in
`tokenizer/prompt-format.ts` (with a test against the model's Jinja chat template rendered by transformers), and, if
its export differs (another cache layout, linear attention), changes in `onnx-adapter.ts` with a reference test
(`src/runtime/__fixtures__/*-reference.json`: logits or greedy tokens from ONNX Runtime in Python).

## When ONNX Runtime is the problem

If a graph needs an operator ONNX Runtime Web's WebGPU backend lacks, or one that's far too slow, first try to
express it with supported operators at export time (`tools/export/` has many such rewrites: asinh, rotary
interleaving, attention masks). If that's not enough, the kernel belongs in the ort-kernel repository
(github.com/mdanyalmalik/onnxruntime-web-kernels): add it there with an operator test, publish a release, and update
`tools/ort/release.json` here (tag, sizes and SHA-256 of the four WebGPU files). `npm install` then installs it and
`npm run build` checks it. That's a separate release cycle: do it only when a graph rewrite can't work.
