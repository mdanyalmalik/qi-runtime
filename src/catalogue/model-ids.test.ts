import { describe, expect, it } from 'vitest';
import { modelIds, similarModelIds, unknownModelText } from './index';

describe('unknown model ids', () => {
  it('suggest the ids they were probably meant to be', () => {
    expect(similarModelIds('smollm2-360m')[0]).toBe('smollm2-360m-instruct');
    expect(similarModelIds('whisper-tiny.en')).toContain('whisper-tiny');
    expect(unknownModelText('smollm2-360m')).toMatch(/Did you mean "smollm2-360m-instruct"/);
    expect(unknownModelText('zzzzzzzzzzzz')).not.toMatch(/Did you mean/);
  });
  it('lists every loadable model once', () => {
    const ids = modelIds();
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).toContain('whisper-tiny');
  });
});
