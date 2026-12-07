import { describe, expect, it } from 'vitest';
import { RuntimeError } from './contract';
import { checkTurns, resolveGenerationOptions } from './generation-options';

const defaults = { maxNewTokens: 1024, temperature: 0.2, topP: 0.9, repetitionPenalty: 1.1, repetitionWindow: 64, contextTokens: 4096 };
const code = (fn: () => unknown) => {
  try {
    fn();
  } catch (err) {
    return err instanceof RuntimeError ? `${err.code}: ${err.message}` : String(err);
  }
  return 'no error';
};

describe('chat request options', () => {
  it('fall back to the model’s defaults, field by field', () => {
    expect(resolveGenerationOptions(defaults, undefined)).toEqual(defaults);
    expect(resolveGenerationOptions(defaults, { maxNewTokens: 8, temperature: undefined })).toEqual({ ...defaults, maxNewTokens: 8 });
  });

  it('name a bad field', () => {
    expect(code(() => resolveGenerationOptions(defaults, { maxNewTokens: 0 }))).toMatch(/^invalid-request: options\.maxNewTokens/);
    expect(code(() => resolveGenerationOptions(defaults, { topP: 2 }))).toMatch(/options\.topP/);
    expect(code(() => resolveGenerationOptions(defaults, { temperature: Number.NaN }))).toMatch(/options\.temperature/);
    expect(code(() => resolveGenerationOptions(defaults, 'fast' as never))).toMatch(/options must be an object/);
  });

  it('turns must be a non-empty list of { role, content }', () => {
    expect(code(() => checkTurns([{ role: 'user', content: 'hi' }]))).toBe('no error');
    expect(code(() => checkTurns([]))).toMatch(/^invalid-request: turns must be a non-empty list/);
    expect(code(() => checkTurns(undefined))).toMatch(/turns must be/);
    expect(code(() => checkTurns([{ role: 'human', content: 'hi' }]))).toMatch(/turns\[0\]/);
    expect(code(() => checkTurns([{ role: 'user', text: 'hi' }]))).toMatch(/turns\[0\]/);
  });
});
