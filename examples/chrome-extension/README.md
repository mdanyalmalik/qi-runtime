# Chrome extension example (Manifest V3)

Transcribes a WAV file with Whisper Tiny, on the GPU, entirely inside the extension.

```sh
npx qi-runtime copy-assets examples/chrome-extension/qi-runtime
```

Then load `examples/chrome-extension` as an unpacked extension (chrome://extensions, Developer mode, Load unpacked)
and click its toolbar button.

What it takes:

- **A page, not the service worker.** The runtime starts a module worker and keeps models in the origin-private file
  system; extension service workers can do neither, so the toolbar button opens `app.html` in a tab. (An offscreen
  document works too, for background use.)
- **WebAssembly allowed**: `"content_security_policy": { "extension_pages": "script-src 'self' 'wasm-unsafe-eval'" }`.
- **The runtime's files inside the extension** (`qi-runtime/`): `index.js` finds its worker and ONNX Runtime's files
  next to it, all served from `chrome-extension://`.
- **Downloads from Hugging Face**: `host_permissions` for huggingface.co and its file hosts (`*.hf.co`).
- **Storage of its own**: `database` and `modelsFolder` name the extension's records and files; the extension's origin
  keeps them apart from every website's anyway.
