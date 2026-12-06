// For reference tests that need local files (exports, model caches) a clean checkout doesn't have. vitest runs a
// suite's body even when describe.skipIf skips it, so a body that reads the missing file throws and fails the whole
// test file; this skips the suite without running its body.

import { describe, it } from 'vitest';

export function describeUnless(skip: boolean): (name: string, body: () => void) => void {
  return (name, body) => (skip ? describe.skip(name, () => it('needs local reference files', () => {})) : describe(name, body));
}
