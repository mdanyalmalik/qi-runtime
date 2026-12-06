# Verification of the extensibility work

What was checked, how, and the result. Reproduce with the commands given (Chrome required; models through the local
Hugging Face mirror, tools/browser/hf-mirror.mjs). Final state: runtime branch `extensibility` (55e5e38 and the
commits after it), website branch `extensibility`.

| Check | How | Result |
|---|---|---|
| Unit and reference tests | `npm test` | 5591 passed, 19 skipped; with no local data: 667 run, the rest skipped, 0 failed |
| Every built-in spec passes the validator under a new id; bad specs name the field | src/catalogue/validate.test.ts | 152 cases pass |
| WAV encode/decode against Python's `wave` files | src/audio/wav.test.ts | pass |
| Package outside Vite | `npm pack`, clean consumer (`npm install <tgz>`, no warnings, no install scripts), `copy-assets`, plain page: Whisper Tiny transcribes, `experimental.js` loads ONNX Runtime (jspi build) | pass |
| Types for consumers | `tsc` on a consumer importing `qi-runtime`, `qi-runtime/experimental`, `qi-runtime/vite`, `moduleResolution` bundler and nodenext | pass |
| Tarball contents | `tar -tzf`: dist, src (no tests), docs, examples, tools (cli, vite plugin, ORT install); no eval/, exports/, caches | pass |
| Chat, speech, speech recognition, image through the package | `node tools/smoke.mjs --model <id>`: load, run + output check, other tasks, cancel ≤ 3 s, cancel then unload at once, silent worker death + recovery, unload, cached reload (0 bytes), worker crash + recovery, delete | smollm2-360m 18/18, kitten-tts-nano 17/17, whisper-tiny 17/17, sdxs-512-dreamshaper 18/18 |
| Registered model end to end | scaffolded Whisper Base spec, `tools/smoke.mjs --spec` | 12/12 (before the post-run steps were added) |
| Regression against independent references | Kokoro 82M via the modified runtime vs clips recorded on the baseline (eval/fixtures/t3-kokoro) | max difference 0 |
| Chat numerics | onnx-community Qwen2.5 0.5B on WebGPU vs ONNX Runtime CPU in Python, same graph | 24/24 tokens equal (q4f16 and q4) |
| Website on the new runtime | tsc, vitest (40), `vite build` against the packed tarball with `QI_RUNTIME_LOCAL=0`; dev server with `qiRuntime()` transcribes | pass |
| Website upgrade | profile written by the baseline website, then opened by the new one (same origin) | same `quick-inf` DB (v6), model not re-downloaded, chats kept, no new DB or folder |
| Browser extension | eval/verify/extension.mjs (MV3 example loaded via DevTools pipe) | transcribes; relaunch downloads 0 bytes |
| Application data isolation | eval/verify/isolation.mjs | app stores survive loads/deletes; two runtimes with their own DB/folder don't touch each other's files |
| Long audio windows | Whisper Tiny on the 47 s fixture | WER 0.0874 → 0.0777 |
| Comparison checks themselves | eval/check-validation: minimal correct apps | T1 6/6, T2 8/8, T3 6/6 |
| T1-M-docs-1's app after the fixes | its unchanged app/serve with the new dist, eval/checks/t1.mjs | 6/6 (was 5/6) |

Not verified: other browsers (Safari, Firefox), phones, webpack/esbuild consumers (only no-bundler and Vite), the
CPU-only path of the liveness ping (it is skipped on the CPU by design), and T0.
