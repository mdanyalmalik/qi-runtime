# Add an export (ONNX files for the browser)

When a model has no ONNX export the runtime can run. Exporters live in `tools/export/`, one script per family,
each with an `export` and a `check` command. The output is uploaded to Hugging Face and pinned in a spec.

## Extension points

- `tools/export/export_<family>.py`: `export SRC OUT` writes the graphs (one folder per graph when a graph is over
  2 GB), the tokenizer and configs; `check SRC OUT [N]` compares the ONNX graphs on ONNX Runtime's CPU against the
  reference implementation (transformers) on a fixed evaluation set and prints the metric for both. Model the new
  script on the closest existing one (`export_whisper.py` for encoder–decoders, `export_parakeet.py` for transducers,
  `export_qwen3_asr.py` for audio encoders feeding a language model, `export_llm.py` for chat models).
- `tools/export/quantize_int4.py`: weight quantization (4-bit MatMuls; `--conv-bits 8` for convolutions,
  `--matmul-bits 8` for small models, `--gather-bits 4` for embedding tables). Choose by the `check` metric, not size.
- A release script (`asr_release.py` is the pattern): model card, licence text from `tools/export/licenses/`, and
  the upload. Uploads are outward-facing: done by a person, once checked.
- The spec: pin the uploaded commit (add-a-model.md; the scaffold fills sizes and hashes).

## Rules

- Rewrite unsupported operations at export time with supported ones (see the rewrites in `export_moonshine.py`),
  and check numerically that the rewrite is the same function.
- Keep the evaluation set and the metric fixed across quantization choices; record the numbers in the model card.
- Exports are memory-heavy: run them one at a time, under `tools/export/guarded.sh` (stops the job if the machine
  starts swapping).
- Licences: only models whose licence allows redistribution; copy the licence text into the upload.

## Acceptance checks

1. `check` on the float export: the metric matches transformers (e.g. word error rate equal or within ~0.3 points,
   a handful of differing outputs at most).
2. `check` on the quantized export: within the tolerance you set before quantizing (write it down first).
3. The browser: register the uploaded files (add-a-model.md) and run `node tools/smoke.mjs --spec …`, then the
   accuracy check in the browser (it must match the Python `check` within noise: the WebGPU kernels differ from the
   CPU ones).
