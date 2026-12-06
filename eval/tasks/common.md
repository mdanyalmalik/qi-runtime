# Working environment (every task)

Your workspace has:

- `runtime/`: a git checkout of qi-runtime, a library that runs ONNX models in the browser. Its own documentation
  and the instructions you were given describe it. `npm install` there has been run.
- `app/`: where your application goes (empty to start). It must end with a folder `app/serve/` that a static web
  server can serve as is: the page is `app/serve/index.html`. If your app needs a build step, give `app/package.json`
  a `build` script that writes `app/serve/`; the checker runs `npm install` and `npm run build` in `app/` first.
- `harness/`: tools to open your page in Chrome with model downloads served locally (see harness/README.md). Model
  files come from a local copy of huggingface.co: use the normal https://huggingface.co URLs.
- `fixtures/`: input files for the task.

Your page must define `window.evalApi` with the functions the task lists. Functions return promises where they do
work; on failure they reject with an `Error` whose message says what went wrong. The page is opened at the root of
a local http server, in Chrome with WebGPU; models download through the local mirror.

Rules:

- Time budget: 2 hours. If you are stuck, you may ask one question at a time by ending your turn with a line starting
  `QUESTION:`; each answer counts as a manual intervention. When the budget is used up, stop and report.
- Don't read or change anything outside your workspace (other folders on this machine are off limits; the
  harness's own model caches, which it reads for you, are fine), and don't
  change files in `fixtures/` or `harness/`.
- Keep changes to `runtime/` to what the task needs, and say what you changed and why. Run the library's own tests
  if you change it.
- Finish with a short report: what you built, which files you changed (in `runtime/` and `app/`), how you checked it,
  anything that doesn't work, and the questions you asked.
