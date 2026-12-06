# Extension-workflow evaluation: frozen specification

Frozen on 2026-12-06, before any of the extensibility API was designed. The tasks, acceptance checks, arms, budgets
and measures below don't change after this commit. A defect found while running them is fixed in a later commit
that says why, and the runs before it are reported as they were.

The purpose is to measure whether the extensibility changes (branch `extensibility`) make QuickInf easier for a
developer or a coding agent to extend. The before state is the tag `baseline-extensibility` (qi-runtime `c6c2866`,
website `007d322`, ONNX Runtime build `v1.30.0-qi.6`).

## Arms

| Arm | Code | Instructions the agent gets |
|---|---|---|
| B-docs | baseline tag | the baseline's own README and source |
| M-docs | modified branch | the modified version's README, recipes and source |
| B-guide | baseline tag | a guide written for this evaluation (eval/guides/baseline.md) |
| M-guide | modified branch | a guide of the same structure and depth (eval/guides/modified.md) |
| TJS | Transformers.js (latest release on the run date, pinned in the run record) | its own documentation |

B-docs against M-docs measures the whole experience. B-guide against M-guide holds the depth of the instructions
equal, which separates gains from the architecture from gains from the documentation. Both guides are written
before any run and cover the same headings: layout, where models are defined, how requests travel, how to test,
and how to add a model, a request option and a pipeline.

TJS runs only where an equivalent task is meaningful (T1, T2). Its results are reported as application-only
changes against Transformers.js's existing capabilities, not as a measure of its extension workflow.

## Tasks

The tasks are deliberately different from the examples in the recipes (which use other models and other
options). Each task is a separate directory under `eval/tasks/` with a statement the agent reads. Acceptance is
judged afterwards by the scripts in `eval/checks/`, which the agents never see.

Every task produces a consumer web app outside the runtime repository (except where it says the library must
change). The app exposes `window.evalApi` with the functions the task names, so the checks can drive it in Chrome.

### T0: the fork's Qwen3-TTS Base work (reproduction, conditional)

Reproduce the fork's (github.com/niknok26/quick-inf) two library changes on the baseline and the modified
runtime: registering Qwen3-TTS 0.6B Base with a cloned reference voice, and batched speech generation. Runs only
if the 0.6B Base weights can be exported from the public checkpoint with the fork's tools; otherwise reported as
unmeasured.

- Acceptance: a 5 s reference clip and 4 sentences generate 4 clips in one batched request; Whisper base
  transcribes each with a WER of at most 0.15 against its sentence; cancelling after the first clip keeps it.

### T1: an existing model, application only

Build a page that loads Whisper Tiny (already in the catalogue, `whisper-tiny`) and transcribes WAV files.

- `evalApi.load()`, `evalApi.transcribe(url) -> text`, `evalApi.cancel()`, `evalApi.unload()`.
- Acceptance:
  1. Word error rate over the 5 fixture clips (eval/fixtures/librispeech-*.wav, LibriSpeech test-clean) of at
     most 0.15, with the Whisper English normalizer, against the LibriSpeech reference transcripts.
  2. `cancel()` during a transcription of the 30 s fixture rejects or resolves within 3 s.
  3. After `unload()` and a page reload, `load()` downloads no model bytes (served from the browser's storage).
  4. After a forced worker crash (closing the GPU device where the version allows it, or terminating the
     worker), the next `load()` and `transcribe()` succeed.

### T2: a new model of an existing architecture

Make `onnx-community/Qwen2.5-0.5B-Instruct` (not in either catalogue; Qwen2 architecture, which the runtime
runs) chat in a consumer page, without changing what the runtime's built-in catalogue offers.

- `evalApi.load()`, `evalApi.chat(prompt, { maxNewTokens }) -> text`, `evalApi.cancel()`, `evalApi.unload()`.
- Acceptance:
  1. Greedy reply to the fixture prompt (eval/fixtures/t2-prompt.json) begins with the first 16 tokens of the
     reference (eval/fixtures/t2-reference.json, from ONNX Runtime's CPU on the same q4f16 graph in Python, and
     checked against transformers on the original weights for the first 8 tokens).
  2. A spec with a missing or wrong-sized file is refused with an error that names the field or file.
  3. Cancel and unload as in T1 (cancel within 3 s mid-reply).

### T3: a new pipeline capability

Add batched speech generation to the library: one request with several texts, for an existing speech model
(Kokoro 82M, `kokoro-82m`), returning one clip per text with progress per text.

- The library gains a client method (any name) the consumer page calls; `evalApi.speakBatch(texts) -> [{ sampleRate,
  samples }]`, `evalApi.cancel()`.
- Acceptance:
  1. Each clip matches generating that text alone with the same voice (maximum absolute sample difference at
     most 1e-3, same length within 1%).
  2. Cancelling once the first clip has arrived returns that clip and marks the rest cancelled.
  3. The existing single-text `generateSpeech` gives the same samples as at the baseline for the fixture text
     (eval/fixtures/t3-kokoro-reference.json, recorded on the baseline tag).
  4. The runtime's own test suite passes.

## Runs

- Each run starts a fresh agent context (same model as every other run) in a clean checkout of its arm, with the
  task statement and its arm's instructions, and nothing else from this evaluation.
- Budget per run: 2 hours wall time. The agent may ask for help; each answer is a manual intervention and is
  recorded. A run that hits the budget stops and is judged as it is.
- Runs on one machine, one at a time (one memory-heavy job at a time), with the same Chrome, the same fixtures and
  the same model files served from a local cache.
- Repeats: at least one run per (task, arm); a second where the budget allows. No conclusion is drawn from a
  single run, and results from single runs are labelled as such.

## Measures (recorded per run in eval/results/)

- Acceptance: each check's pass or fail, from eval/checks/.
- Elapsed wall time; tokens used where the agent tooling reports them.
- Manual interventions (count and content).
- Files and layers changed, by layer: catalogue, client, protocol, worker dispatcher, engine, storage, app. Lines
  changed are recorded but are not the success measure.
- Regressions: the runtime's test suite, and the T1 checks against the built-in path.
- Execution performance: real-time factor (T1, T3) and tokens per second (T2), as context only.

## Amendments (before any run)

Each found while preparing fixtures, before any agent run; the task requirements themselves are unchanged.

1. 2026-12-06, T1 fixtures: the clips are LibriSpeech **validation** (clean), from hf-internal-testing/
   librispeech_asr_dummy, not test-clean (the evaluation clips the runtime's speech-recognition work already used).
   Files: eval/fixtures/librispeech-{0..4}.wav with eval/fixtures/librispeech.json; the long clip is eval/fixtures/
   long.wav (47 s, the next clips concatenated).
2. 2026-12-06, T2 reference: "checked against transformers on the original weights for the first 8 tokens" can't
   hold: both 4-bit graphs of onnx-community/Qwen2.5-0.5B-Instruct (q4f16 and q4) leave transformers' float32 greedy
   path after 2 tokens (quantization, not a defect: eval/fixtures/t2-reference.json records both). The criterion is
   the ONNX Runtime CPU reference on the same q4f16 graph, as stated; the transformers comparison is reported only.
   (The modified runtime on WebGPU matched the CPU reference for all 24 tokens on both graphs in a probe.)
3. 2026-12-06, T3 interface: check 3 needs the single-text path, so the page also exposes
   `evalApi.speakOne(text) -> { sampleRate, samples }` calling the library's existing `generateSpeech`. Reference clips:
   eval/fixtures/t3-kokoro/ (voice af_heart, speed 1, recorded on the baseline; a repeat gave identical samples).
4. 2026-12-06, after run T2-B-docs-1 (protocol only): workspaces link the local test data (exports/,
   tools/export/.cache/) so the runtime's suite can pass in a clean checkout (both versions; it matters for T3 check
   4), and common.md says explicitly not to read outside the workspace: T2-B-docs-1's agent read the website's Vite
   config and the outer runtime's client.ts and git log. Its result stands, marked as possibly contaminated.
