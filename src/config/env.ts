// Build facts the runtime reads, in one place. Under Vite (the website, and anyone importing the TypeScript source
// through Vite) they come from import.meta.env; the published package (tools/build.mjs) swaps this file for
// env.dist.ts, where development features are off.

/** A development build: debug requests, the local model mirror and the simulation switches work. */
export const DEV: boolean = import.meta.env?.DEV === true;
