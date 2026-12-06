import { describe, expect, it } from 'vitest';
import { decodeWav, encodeWav, encodeWavBytes, toMono } from './wav';
import fixtures from './wav-fixtures.json';

// Fixtures written by Python's standard library (wave module, and the float file by hand from the RIFF spec), not by
// encodeWav, with the samples they hold.
const bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

describe('encodeWav', () => {
  it('writes a mono 16-bit header and the pieces in order, clipped to [-1, 1]', async () => {
    const blob = encodeWav([new Float32Array([0, 0.5]), new Float32Array([-1, 2])], 24000);
    const view = new DataView(await blob.arrayBuffer());
    expect(blob.size).toBe(44 + 8);
    expect(blob.type).toBe('audio/wav');
    expect(view.getUint32(24, true)).toBe(24000);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(40, true)).toBe(8);
    // 0.5 × 32767 = 16383.5, which DataView truncates.
    expect([0, 1, 2, 3].map((i) => view.getInt16(44 + i * 2, true))).toEqual([0, 16383, -32768, 32767]);
  });

  it('takes one array as well as pieces', () => {
    expect(encodeWavBytes(new Float32Array([0.25, -0.25]), 16000)).toEqual(encodeWavBytes([new Float32Array([0.25]), new Float32Array([-0.25])], 16000));
  });
});

describe('decodeWav', () => {
  it('reads 16-bit stereo, skipping other chunks', () => {
    const f = fixtures.pcm16Stereo;
    const wav = decodeWav(bytes(f.b64));
    expect(wav.sampleRate).toBe(f.rate);
    expect([...wav.channels[0]!]).toEqual(f.left);
    expect([...wav.channels[1]!]).toEqual(f.right);
  });

  it.each([
    ['8-bit', fixtures.pcm8Mono],
    ['24-bit', fixtures.pcm24Mono],
    ['32-bit float', fixtures.float32Mono],
  ])('reads %s mono', (_, f) => {
    const wav = decodeWav(bytes(f.b64));
    expect(wav.sampleRate).toBe(f.rate);
    expect(wav.channels).toHaveLength(1);
    expect([...wav.channels[0]!]).toEqual(f.samples);
  });

  it('reads back what encodeWav writes (to 16-bit precision)', () => {
    const audio = new Float32Array([0, 0.1, -0.7, 0.999]);
    const wav = decodeWav(encodeWavBytes(audio, 22050));
    expect(wav.sampleRate).toBe(22050);
    wav.channels[0]!.forEach((s, i) => expect(s).toBeCloseTo(audio[i]!, 4));
  });

  it('refuses what is not a WAV file', () => {
    expect(() => decodeWav(new Uint8Array(20))).toThrow(/Not a WAV/);
  });
});

describe('toMono', () => {
  it('averages the channels', () => {
    expect([...toMono([new Float32Array([1, 0]), new Float32Array([0, -1])])]).toEqual([0.5, -0.5]);
  });
});
