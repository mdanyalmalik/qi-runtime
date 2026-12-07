// What an application can choose when it creates the runtime (new RuntimeClient(options) / getRuntimeClient(options)).

import type { ModelRegistration } from '../catalogue/registry';

/** Options of the runtime client; all are optional. */
export interface RuntimeOptions {
  /**
   * Models to add to the built-in catalogues, each `{ task, spec }` (catalogue/validate.ts checks them; an invalid
   * one throws a ModelSpecError naming the field). Register models here rather than later with registerModels:
   * the model store deletes files no known model uses when it starts (see removeUnlistedFiles).
   */
  models?: readonly ModelRegistration[];
  /** IndexedDB database for the runtime's own records (default 'qi-runtime'). Application data never goes in its stores. */
  database?: string;
  /**
   * Origin-private (OPFS) folder for downloaded model files (default 'qi-runtime-models'). Each database needs a folder
   * of its own: the store deletes files its database has no record of. Two runtimes on one origin with different
   * databases must use different folders.
   */
  modelsFolder?: string;
  /**
   * The worker script. Default: the runtime's own, next to the client module (the package's dist/, or the TypeScript
   * source under Vite). Set it when the files are served from somewhere else, e.g. an extension's
   * chrome.runtime.getURL('qi-runtime/runtime.worker.js').
   */
  workerUrl?: string | URL;
  /** Delete saved model files that no built-in or registered model uses, when the store starts (default true). */
  removeUnlistedFiles?: boolean;
  /**
   * Downloads that carry on in the background on Android Chrome (background-download.ts): the service worker
   * script to register (the website's public/background-download-sw.js) and its scope. Off when absent.
   */
  backgroundDownloads?: { serviceWorkerUrl: string; scope: string; iconUrl?: string };
}
