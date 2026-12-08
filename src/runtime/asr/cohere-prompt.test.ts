import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import fixture from './__fixtures__/cohere-asr.json';
import { coherePrompt, type CohereConfig } from './cohere-prompt';
import { joinText } from './join-text';

// cohere.json is written by tools/export/export_cohere_asr.py beside the exported graphs.
const CONFIG = new URL('../../../exports/asr/cohere-transcribe-2.0-nano/q8g4/cohere.json', import.meta.url);
describe.skipIf(!existsSync(CONFIG))('coherePrompt (vs the processor’s chat template)', () => {
  const cfg = existsSync(CONFIG) ? (JSON.parse(readFileSync(CONFIG, 'utf8')) as CohereConfig) : null;
  for (const { language, mode, ids } of fixture.prompts) {
    it(`${language}, ${mode}`, () => expect(coherePrompt(cfg!, language, mode)).toEqual(ids));
  }
  it('verbatim unless clean is asked for', () => expect(coherePrompt(cfg!, 'en', undefined)).toEqual(coherePrompt(cfg!, 'en', 'verbatim')));
  it('detects a language the model has no token for', () => expect(coherePrompt(cfg!, 'ru', 'verbatim')).toEqual(coherePrompt(cfg!, 'auto', 'verbatim')));
});

describe('joinText', () => {
  it('spaces Latin text', () => expect(joinText('Hello there.', 'General Kenobi.')).toBe('Hello there. General Kenobi.'));
  it('starts with the first text', () => expect(joinText('', '你好。')).toBe('你好。'));
  it('joins Chinese and Japanese without a space', () => {
    expect(joinText('很多人认为他们并非恐龙。', '他被找到时')).toBe('很多人认为他们并非恐龙。他被找到时');
    expect(joinText('わけです。', '社会化の')).toBe('わけです。社会化の');
  });
  it('spaces where either side is Latin', () => {
    expect(joinText('他被发现。', 'Mala said')).toBe('他被发现。 Mala said');
    expect(joinText('called Mala', '医生')).toBe('called Mala 医生');
  });
  it('spaces Korean (written with spaces)', () => expect(joinText('취소했다.', '미국')).toBe('취소했다. 미국'));
});
