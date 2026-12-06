# Extending qi-runtime: which recipe

Find the first row that fits. Each recipe names its extension points (the files you change) and ends with
acceptance checks you can run.

| Situation | Kind of change | Code? | Recipe |
|---|---|---|---|
| The model's ONNX files have the same graphs, inputs and outputs as a built-in model's (another size, a fine-tune, a re-quantization), or a chat model exported in the ONNX Runtime GenAI layout with a prompt format the runtime knows | **configuration** | none: a spec | [add-a-model.md](add-a-model.md) |
| A model runs, but you need a new kind of request on its engine (count tokens, a batch, scores, a new option) | **task** | small: types, one handler, an engine method | [add-a-task.md](add-a-task.md) |
| The architecture is new to the runtime: other graphs, other inputs, different pre- or post-processing (a new speech recognizer family, a new TTS design) | **pipeline** | yes: catalogue type, engine branch, tests, usually an exporter | [add-a-pipeline.md](add-a-pipeline.md) |
| You need ONNX files for a PyTorch / transformers model that nobody has exported for the browser | **export** | Python under tools/export | [add-an-export.md](add-an-export.md) |
| An operator is missing or slow in ONNX Runtime Web's WebGPU backend | **kernel** | C++/WGSL in the ort-kernel repository | [add-a-pipeline.md § kernels](add-a-pipeline.md#when-onnx-runtime-is-the-problem) |

How to tell configuration from a new architecture: draft a spec with `tools/scaffold/model-spec.mjs --like <closest
built-in>`. If every file maps to one of the repository's files and `validateModel` accepts it, and the smoke check
passes, it's configuration. If the repository has graphs the built-in model doesn't (or lacks ones it has), or the
graph's inputs and outputs differ (open it in Netron or `onnx.load`), it's a pipeline or an export.

## The checks every recipe uses

- `npm test` and `npm run typecheck`: unit and reference tests. Expected values in tests come from an independent
  implementation (transformers, ONNX Runtime in Python, Python's standard library) and are never edited to make a
  test pass.
- `node tools/smoke.mjs --model <id>` or `--spec <registration.json>`: in Chrome, with the built package and a local
  mirror of huggingface.co: load (download, verify, save), the model's request and an output check, its other
  tasks, cancel (must stop within 3 s), unload, reload from storage (nothing downloaded), a worker crash and recovery,
  deleting the files, and no console errors.
- Accuracy, where the model has a measure: the model family's `check` in its exporter (Python, ONNX Runtime CPU against
  transformers), and for speech recognition `asr-bench.html` in the website (word error rate in the browser).
