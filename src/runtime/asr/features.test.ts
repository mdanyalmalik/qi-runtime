import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BpeTokenizer } from '../../tokenizer/bpe-tokenizer';
import fixture from './__fixtures__/whisper-features.json';
import parakeet from './__fixtures__/parakeet-features.json';
import cohere from './__fixtures__/cohere-asr.json';
import { fft, parakeetFeatures, resample, WHISPER_FRAMES, whisperFeatures, speechWindows } from './features';

const fromB64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer;
const audio = Float32Array.from(new Int16Array(fromB64(fixture.audio_int16)), (v) => v / 32767);

describe('whisperFeatures (vs transformers’ WhisperFeatureExtractor)', () => {
  for (const mels of [80, 128]) {
    it(`matches at ${mels} bands`, () => {
      const expected = new Float32Array(fromB64(fixture.features[String(mels) as '80' | '128']));
      const got = whisperFeatures(audio, mels);
      let worst = 0;
      for (let m = 0; m < mels; m++) {
        for (let f = 0; f < fixture.frames; f++) {
          worst = Math.max(worst, Math.abs(got[m * WHISPER_FRAMES + f]! - expected[m * fixture.frames + f]!));
        }
      }
      expect(worst).toBeLessThan(2e-3);
    });
  }
});

describe('parakeetFeatures (vs transformers’ ParakeetFeatureExtractor)', () => {
  it('matches', () => {
    const expected = new Float32Array(fromB64(parakeet.features));
    const got = parakeetFeatures(audio);
    expect(got.frames).toBe(parakeet.frames);
    let worst = 0;
    for (let i = 0; i < expected.length; i++) worst = Math.max(worst, Math.abs(got.features[i]! - expected[i]!));
    expect(worst).toBeLessThan(2e-3);
  });
});

describe('parakeetFeatures as Cohere Transcribe 2 reads them (vs transformers’ CohereAsrFeatureExtractor, no dither)', () => {
  it('matches', () => {
    const expected = new Float32Array(fromB64(cohere.features));
    const got = parakeetFeatures(audio);
    expect(got.frames).toBe(cohere.frames);
    let worst = 0;
    for (let i = 0; i < expected.length; i++) worst = Math.max(worst, Math.abs(got.features[i]! - expected[i]!));
    expect(worst).toBeLessThan(2e-3);
  });
});

describe('fft', () => {
  it('matches a direct DFT at 400 and 512 points', () => {
    for (const n of [400, 512]) {
      const re = Float64Array.from({ length: n }, (_, i) => Math.sin(i * 0.37) + (i % 7) * 0.1);
      const im = new Float64Array(n);
      const xr = re.slice();
      fft(re, im);
      for (const k of [0, 1, 5, 99, n / 2, n - 1]) {
        let sr = 0;
        let si = 0;
        for (let j = 0; j < n; j++) {
          sr += xr[j]! * Math.cos((-2 * Math.PI * j * k) / n);
          si += xr[j]! * Math.sin((-2 * Math.PI * j * k) / n);
        }
        expect(re[k]).toBeCloseTo(sr, 8);
        expect(im[k]).toBeCloseTo(si, 8);
      }
    }
  });
});

describe('resample', () => {
  it('keeps a 440 Hz tone and its level from 48 kHz to 16 kHz', () => {
    const input = Float32Array.from({ length: 48000 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48000));
    const out = resample(input, 48000, 16000);
    expect(out.length).toBe(16000);
    for (const i of [1000, 5000, 12345]) expect(out[i]!).toBeCloseTo(0.5 * Math.sin((2 * Math.PI * 440 * i) / 16000), 2);
  });
});

const TOKENIZER = new URL('../../../exports/asr/whisper-tiny/tokenizer.json', import.meta.url);
describe.skipIf(!existsSync(TOKENIZER))('Whisper tokenizer decode (vs transformers)', () => {
  const tokenizer = existsSync(TOKENIZER) ? BpeTokenizer.fromJSON(JSON.parse(readFileSync(TOKENIZER, 'utf8'))) : null;
  for (const { ids, text } of fixture.decode) {
    it(JSON.stringify(text), () => {
      expect(tokenizer!.decode(ids, { skipSpecialTokens: true })).toBe(text);
    });
  }
});

describe('speechWindows', () => {
  const rate = 16000;
  const tone = (seconds: number, quietFrom = -1, quietTo = -1) => {
    const a = new Float32Array(Math.round(seconds * rate));
    for (let i = 0; i < a.length; i++) {
      const t = i / rate;
      a[i] = t >= quietFrom && t < quietTo ? 0 : 0.5 * Math.sin(2 * Math.PI * 220 * t);
    }
    return a;
  };

  it('keeps audio up to one window whole', () => {
    expect(speechWindows(tone(12))).toEqual([[0, 12 * rate]]);
    expect(speechWindows(new Float32Array(0))).toEqual([[0, 0]]);
  });

  it('cuts long audio in a pause near the end of the window', () => {
    const w = speechWindows(tone(50, 27, 27.4));
    expect(w).toHaveLength(2);
    const cut = w[0]![1] / rate;
    expect(cut).toBeGreaterThan(27);
    expect(cut).toBeLessThanOrEqual(27.4);
    expect(w[1]).toEqual([w[0]![1], 50 * rate]);
  });

  it('never makes a window longer than the maximum, and covers the audio in order', () => {
    const audio = tone(95);
    const w = speechWindows(audio);
    expect(w[0]![0]).toBe(0);
    expect(w.at(-1)![1]).toBe(audio.length);
    for (let i = 0; i < w.length; i++) {
      expect(w[i]![1] - w[i]![0]).toBeLessThanOrEqual(30 * rate);
      if (i > 0) expect(w[i]![0]).toBe(w[i - 1]![1]);
    }
  });
});
