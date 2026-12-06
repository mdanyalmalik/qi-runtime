import type { Plugin } from 'vite';

/** Vite settings for applications that import qi-runtime's TypeScript source (see vite-plugin.mjs). */
export function qiRuntime(options?: { root?: string }): Plugin;
