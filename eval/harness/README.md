# Browser harness for this task

The same for every run of the evaluation. Node 22+ and Google Chrome.

- `hf-mirror.mjs`: `startHfMirror()` starts a local stand-in for https://huggingface.co (files cached under
  `.cache/` next to it, fetched from the real site once). `mirror.bytesServed()` counts what was downloaded.
- `chrome.mjs`: `launchChrome({ mirrorPort, profile })` starts Chrome with WebGPU, sends huggingface.co requests to
  the mirror, and returns `{ navigate(url), evaluate(js), evaluateInWorkers(js), problems, close() }`. Pass a
  `profile` folder to keep the browser's storage between launches.
- `static-server.mjs`: `serveFolder(dir)` serves a folder over http://127.0.0.1.
- `open-app.mjs`: `node harness/open-app.mjs <folder to serve> [js expression ...]` serves the folder, opens it in
  Chrome with the mirror, evaluates each expression in the page (awaiting promises) and prints the results and any
  console errors.

Your app is checked the same way: its `serve/` folder is served as a static site (after `npm run build` in `app/` if
`app/package.json` has a build script) and its page's `window.evalApi` is called.
