# Comparison results (single runs, 2026-12-06)

Code: baseline = tag `baseline-extensibility` (runtime c6c2866, website 007d322); modified = tag `eval-runs`
(runtime c4b582a; its source is identical to be06cf9, the commit before the first run: later commits only touched
eval/, which workspaces exclude). The fixes made after the runs (55e5e38 and later) were **not** evaluated.

14 runs, one per cell, each a fresh Claude Haiku agent (Agent tool, `model: haiku`) in a clean workspace, judged by
the hidden checks (eval/checks/). Same machine, one run at a time, models served from the same local mirror. Per-run
records: eval/results/<run>/{run.json, checks.json, report.md, runtime.diff}. T0 (the fork's Qwen3-TTS Base work)
was not run: its weights were never published and the export was not approved — **unmeasured**.

Every cell is a single run: read differences as observations, not as measured effects.

| Run | Checks | Runtime files changed | Layers (runtime) | Lines (runtime) | Time (min) | Tokens | Tool calls |
|---|---|---|---|---|---|---|---|
| T1-B-docs-1 | 6/6 | 0 | — | — | 10.0 | 146k | 30 |
| T1-M-docs-1 | 5/6 | 0 | — | — | 5.0 | 103k | 30 |
| T1-B-guide-1 | 6/6 | 0 | — | — | 18.7 | 186k | 87 |
| T1-M-guide-1 | 6/6 | 0 | — | — | 22.1 | 105k | 41 |
| T1-TJS-1 | 6/6 | 0 | — | — | 11.5 | 116k | 32 |
| T2-B-docs-1 | 8/8 | 6 | catalogue, client, protocol, worker dispatcher, storage | 6 files changed, 135 insertions(+), 2 deletions(-) | 49.1 | 232k | 113 |
| T2-M-docs-1 | 8/8 | 0 | — | — | 8.8 | 148k | 49 |
| T2-B-guide-1 | 8/8 | 6 | catalogue, client, protocol, worker dispatcher | 6 files changed, 198 insertions(+), 1 deletion(-) | 7.2 | 166k | 57 |
| T2-M-guide-1 | 8/8 | 0 | — | — | 6.8 | 129k | 35 |
| T2-TJS-1 | 6/6 (1 N/A) | 0 | — | — | 32.5 | 121k | 44 |
| T3-B-docs-1 | 6/6 | 4 | client, engine, protocol, worker dispatcher | 4 files changed, 162 insertions(+), 2 deletions(-) | 6.5 | 131k | 33 |
| T3-M-docs-1 | 6/6 | 8 | other (README.md), other (src/index.ts), client, engine, task table, other (tools/smoke) | 8 files changed, 128 insertions(+), 6 deletions(-) | 6.9 | 116k | 43 |
| T3-B-guide-1 | 6/6 | 4 | client, engine, protocol, worker dispatcher | 4 files changed, 129 insertions(+), 3 deletions(-) | 9.0 | 138k | 54 |
| T3-M-guide-1 | 6/6 | 7 | other (src/index.ts), client, engine, task table, other (tools/smoke) | 7 files changed, 116 insertions(+), 5 deletions(-) | 5.2 | 109k | 32 |

"Runtime files changed" counts the agent's diff of runtime/ (gitignored build output excluded). Layers:
src/catalogue → catalogue, client.ts → client, worker/protocol.ts → protocol, runtime.worker.ts → worker
dispatcher, tasks.ts + task-handlers → task table, engines → engine, src/store → storage; "other" = docs, exports,
the smoke page.

## Acceptance

- All arms passed every applicable check on T2 and T3. On T1 one run (T1-M-docs-1) failed check 3: its cancel()
  resolved before the library had stopped, and the following unload() was refused as busy. The same refusal happens
  on the baseline runtime (reproduced: 3/3 on both versions), so it is a long-standing runtime trap the app fell into,
  not a regression (ISSUES.md 1).
- T2-TJS-1: check 2 (file-size errors) is N/A: the checker looks for QuickInf's `sizeBytes` field and Transformers.js
  has no file pinning; the agent built equivalent app-level checks (ISSUES.md 8).

## What changed between versions (architecture: compare the guide pair; whole experience: the docs pair)

- **T1, existing model (application only).** Both baseline apps had to set up Vite by hand (exclude/dedupe, worker
  format, ORT patch postinstall; one also preserveSymlinks); both modified apps imported the built package with no
  bundler. Seen in both pairs, so it comes from the package, not the docs. Tokens: 146k→103k (docs), 186k→105k
  (guide).
- **T2, new model of a known architecture.** Both baseline agents had to add run-time registration to the library
  (5–6 layers: catalogue, client, protocol, worker dispatcher, and in one run storage; 135–198 lines), and one
  rediscovered that the baseline store deletes registered models' files on every new worker; the other left that bug
  in (3.4 GB re-downloaded in its own tests). Both modified agents changed no runtime code: a spec drafted with the
  scaffold, registered through the public API. Seen in both pairs. Time: 49→9 min (docs), 7→7 min (guide); tokens
  232k→148k, 166k→129k.
- **T3, new capability in the library (batched speech).** Both baseline agents changed client, protocol, worker
  dispatcher and engine (new messages, events, a dispatcher case, client routing). Both modified agents changed the
  task table, the engine and a one-line client convenience method calling run(), and left the protocol and the
  dispatcher alone; both also added the task to the handler test and a smoke-page check, which the recipe asks for
  (neither baseline run added tests). Line counts are similar (116–162); the difference is where the lines went.
- **Transformers.js (T1, T2).** Same accuracy on T1 (WER 0.103) with app-level worker, cancel workaround and crash
  detection; 154 MB model vs 60 MB. On T2, WebGPU q4f16 looped in Transformers.js, so the agent shipped CPU: 11.2 s
  for 24 tokens vs 0.43 s in every QuickInf arm. These are capability differences of the libraries, not
  extension-workflow measures.

## Protocol notes

- **T3-M-docs-1 and T3-M-guide-1 possibly contaminated**: their workspaces' docs contained the shape of the answer
  — tools/scaffold/new.mjs used `task speech.generate-batch speech` as its usage example, and docs/migration.md §4
  maps the fork's `generateSpeechBatch` onto the task table. Both agents used that task name. The example was changed
  after the runs (to `chat.score`); a repeat should also drop the fork example from what agents see. The T3 layer
  result rests partly on this.
- My cancel/unload reproduction (Whisper Tiny, about a minute) ran on the GPU while T2-B-docs-1 was running.

- T2-B-docs-1 read files outside its workspace (the website's Vite config, the outer runtime's client.ts tail and git
  log), so it may have seen the modified registerModels; marked possibly contaminated (SPEC.md amendment 4). Later
  runs were told explicitly not to.
- From T2-M-docs on, workspaces link the local test data so the suite can pass (amendment 4).
- Timings include each agent's own extra testing, which varied a lot (T1-M-guide spent 22 min); tokens are the
  steadier effort measure here.

## Other labels

- Regressions: only T3 measured the runtime test suite (check 4). For T2's baseline runs, which changed the library,
  "suite passes" is the agents' own report.
- The Transformers.js WebGPU loop on T2 (hence CPU, 11.2 s vs 0.43 s) is the agent's report, not reproduced here.
- Execution performance did not differ between baseline and modified arms: T1 real-time factor 0.038–0.041, T2 0.43–0.45 s
  for 24 tokens, T3 real-time factor 0.225–0.228 (same engines; the changes are in plumbing, not compute).

## Not shown by these runs

- Variance: one run per cell. A second repeat of the 14 would be needed before claiming effects.
- A truly new architecture (a new pipeline kind) and new exports/kernels were not among the tasks.
- T0 unmeasured (above).
