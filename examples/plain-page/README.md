# No-bundler example

```sh
npm install qi-runtime-<version>.tgz          # or the package from wherever you install it
npx qi-runtime copy-assets examples/plain-page/qi-runtime
npx serve examples/plain-page                  # any static server
```

Open the page in a browser with WebGPU (Chrome or Edge, Safari 26+). Models download once from Hugging Face and are
kept in the browser's storage. For several CPU threads (no GPU), serve the page cross-origin isolated
(`Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`).
