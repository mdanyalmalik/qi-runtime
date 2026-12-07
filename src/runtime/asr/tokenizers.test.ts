import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BpeTokenizer } from '../../tokenizer/bpe-tokenizer';
import fixture from './__fixtures__/asr-tokenizers.json';
import cohere from './__fixtures__/cohere-asr.json';
import { PieceDecoder } from './piece-decoder';
import { parseQwen3Asr, qwen3AsrPrompt } from './qwen3-asr-text';

const HF = new URL('../../../tools/export/.cache/hf/', import.meta.url);
const json = (dir: string) => JSON.parse(readFileSync(new URL(`${dir}/tokenizer.json`, HF), 'utf8'));
const has = (dir: string) => existsSync(new URL(`${dir}/tokenizer.json`, HF));

for (const [name, dir] of [['moonshine', 'moonshine-streaming-tiny'], ['parakeet', 'parakeet-tdt-0.6b-v3']] as const) {
  describe.skipIf(!has(dir))(`PieceDecoder: ${name} (vs transformers)`, () => {
    const decoder = has(dir) ? new PieceDecoder(json(dir)) : null;
    for (const { ids, text } of fixture.pieces[name]) {
      it(JSON.stringify(text), () => expect(decoder!.decode(ids)).toBe(text));
    }
  });
}

describe.skipIf(!has('cohere-transcribe-2.0-nano'))('PieceDecoder: Cohere Transcribe 2 (vs transformers)', () => {
  const decoder = has('cohere-transcribe-2.0-nano') ? new PieceDecoder(json('cohere-transcribe-2.0-nano')) : null;
  for (const { ids, text } of cohere.decode) {
    it(JSON.stringify(text), () => expect(decoder!.decode(ids)).toBe(text));
  }
});

describe.skipIf(!has('qwen3-asr-0.6b-hf'))('Qwen3-ASR prompt (vs transformers)', () => {
  const tokenizer = has('qwen3-asr-0.6b-hf') ? BpeTokenizer.fromJSON(json('qwen3-asr-0.6b-hf')) : null;
  it('detects the language when none is given', () => {
    const { ids, audioStart } = qwen3AsrPrompt(tokenizer!, 3);
    expect(ids).toEqual(fixture.qwen.auto);
    expect(ids.slice(audioStart, audioStart + 3)).toEqual([151676, 151676, 151676]);
  });
  it('prefills the language when given', () => expect(qwen3AsrPrompt(tokenizer!, 3, 'en').ids).toEqual(fixture.qwen.english));
  it('decodes and parses the output', () => {
    const text = tokenizer!.decode(fixture.qwen.output);
    expect(parseQwen3Asr(text)).toEqual({ text: 'Hello there.', language: 'en' });
  });
});

describe('parseQwen3Asr', () => {
  it('reads "language None" as no language', () => expect(parseQwen3Asr('language None<asr_text>')).toEqual({ text: '', language: undefined }));
  it('passes text without a marker through', () => expect(parseQwen3Asr(' hi ')).toEqual({ text: 'hi' }));
});
