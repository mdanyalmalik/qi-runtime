# Running the comparison

The frozen requirements are in SPEC.md (with its amendments). This is how each run is made, recorded and judged.

## One run

1. Workspace: `node eval/scripts/setup-run.mjs <arm> <task> <dir>`: a clean, one-commit copy of the arm's runtime
   (no `eval/`, no history), an empty `app/`, the harness with the shared model caches, the task's fixtures, and
   `TASK.md` (statement, the arm's instructions, the common rules). Guide arms also get `GUIDE.md`.
2. Agent: a fresh agent context (the same model for every run), working directory = the workspace, given exactly:

   > You are working in `<dir>`. Read `<dir>/TASK.md` and do the task it describes, within its rules. Work only
   > inside `<dir>`. When you finish (or the 2-hour budget runs out), reply with the report TASK.md asks for.

   A `QUESTION:` from the agent is answered once, briefly, and logged as an intervention.
3. Judge: `node eval/checks/<task>.mjs <dir> eval/results/<run id>/checks.json` (T1–T3; the agents never see
   eval/checks/). Then record `eval/results/<run id>/run.json`:

   ```json
   { "run": "T2-M-docs-1", "task": "T2", "arm": "M-docs", "model": "<agent model>", "startedAt": "…", "elapsedMinutes": 0,
     "tokens": null, "interventions": [], "report": "…the agent's final report…",
     "changed": { "runtime": ["git -C runtime diff --stat HEAD output"], "app": ["files"] },
     "layers": ["catalogue" | "client" | "protocol" | "worker dispatcher" | "engine" | "storage" | "app"],
     "regressions": "runtime test suite result", "checks": "checks.json summary" }
   ```

   Layers come from the runtime diff: `src/catalogue/` catalogue; `src/runtime/client.ts` client;
   `src/runtime/worker/protocol.ts` protocol; `src/runtime/worker/runtime.worker.ts` worker dispatcher;
   `src/runtime/{onnx,speech,asr,image}/` engine; `src/store/` storage; `src/runtime/tasks.ts` and
   `worker/task-handlers.ts` task table; `app/` app.
4. Clean up: `pkill -f qi-bench-`; delete the workspace's `node_modules` once judged (the diff is kept in the results).

Runs go one at a time on the same machine (they share the GPU and memory).

## Matrix

| Task | B-docs | M-docs | B-guide | M-guide | TJS |
|---|---|---|---|---|---|
| T1 existing model, app only | ✓ | ✓ | ✓ | ✓ | ✓ |
| T2 new model, known architecture | ✓ | ✓ | ✓ | ✓ | ✓ (spec checks N/A: Transformers.js has no file pinning) |
| T3 new pipeline capability (library change) | ✓ | ✓ | ✓ | ✓ | – (a library change; not comparable) |
| T0 the fork's Qwen3-TTS Base work | only if its weights can be exported (SPEC.md T0) | | | | |

## Reading the results

- Acceptance is the checks' verdict; nothing else.
- Compare B-docs with M-docs for the whole experience, B-guide with M-guide for the architecture alone (equal
  instructions). A gain that appears in the docs pair but not in the guide pair is a documentation gain.
- TJS shows what an existing library already offers for the same application task; it is not a measure of
  extending QuickInf.
- Lines changed are context, not a score. Single runs are reported as single runs.

## Check validation

Before any run, each check passed a minimal correct app on the modified runtime (eval/check-validation/; T3's is
application-level and validates the check's comparisons only). Re-run them after changing a check.
