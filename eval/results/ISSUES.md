# Issues found during the comparison runs (to fix after the runs, so every arm tests the same code)

1. **unload()/load() refuse during a cancel's wind-down** (run T1-M-docs-1). After `cancel()`, the worker stays
   `stopping` until the engine reaches its next step; an `unload()` in that window throws `busy: Stop the current
   response before unloading.` A reasonable app (resolving its own promise on cancel) fell into it. Fix: let
   `unload()`/`load()` wait for a request that is already stopping (bounded), or make cancel's handle settle only
   once the worker is idle and document it.
2. **A worker that dies silently mid-request is only caught by the 300 s watchdog** (run T1-B-guide-1 report;
   both versions). The watchdog counts silence only in busy states; a worker closed with no error event leaves a
   pending request hanging. Fix: a cheap liveness ping while requests are pending, or treat no progress + no answer to
   a ping as a crash.
3. **tools/build.mjs finds onnxruntime-web from npm's INIT_CWD** (run T1-M-guide-1). Run from an app's npm script
   (`node ../runtime/tools/build.mjs`), it looks in the app, not the runtime; the agent had to pass the runtime path.
   Fix: build.mjs should look in its own repository first.
4. **Long audio is cut into 30 s windows without overlap** (T1-M-guide-1 report; both versions): words at a boundary
   can be split. Fix: overlap windows (or cut at silence) and merge.
5. **Setup is still the main friction** (all T1 runs). Observed:
   - Source/Vite consumers (both baseline arms, and anyone importing qi-runtime's TypeScript) must hand-write Vite
     config (optimizeDeps.exclude, dedupe onnxruntime-web, worker format, fs.allow), a postinstall running patch-ort
     and ort/install, and one run also needed `resolve.preserveSymlinks` so the runtime's onnxruntime-web import hit
     the patched copy. Fix: ship a Vite plugin (`qi-runtime/vite`) that does all of it, and a one-line postinstall
     helper; or steer source consumers to the package.
   - Package consumers still need a manual `copy-assets` step and to know where the assets land; one agent wrote its
     own build script to rebuild the runtime and copy dist (and hit issue 3). Fix: a documented starter (`npx
     qi-runtime init` or a template) and a bundler note per tool (Vite, webpack, esbuild).
   - `npm install` warns that qi-runtime's lifecycle script needs approval (npm allow-scripts); the ORT install step
     fetches from GitHub unless cached, so an offline install fails. Fix: no lifecycle scripts for package consumers
     (dist already carries ORT); document the source path's network need.
   - Agents wrote their own WAV parsing/resampling and dead-worker detection in several runs; the runtime has
     decodeWav/resample (docs could surface them earlier) and lacks silent-death detection (issue 2).
6. **Ten reference test files fail instead of skipping without local export data** (found preparing T3; both
   versions): they read exports/… and tools/export/.cache/… tokenizers and the G2P lexicon, which aren't in a clean
   checkout. Fix: skip when the file is missing, as the other reference tests do. (Runs from T2-M-docs on get these
   folders linked in, so the suite can pass.)
7. **Registered models in the baseline lose their files on every new worker** (T2-B-docs-1 found it while adding
   registration to the baseline): the store deletes files no catalogue model lists. The modified version already
   handles this (the client sends registrations before the store starts); noted as evidence for the design.
8. **Checker limitation (eval, not runtime)**: T2 check 2 only recognises file sizes named `sizeBytes`; a spec
   shaped differently (T2-TJS-1 used `size`) can't be exercised. Scored N/A for Transformers.js per RUNNING.md.
