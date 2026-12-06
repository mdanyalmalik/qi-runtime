import { describe, expect, it } from 'vitest';
import { resample, StreamResampler } from './features';
import { LiveTranscriber, type LiveTranscript } from './live-transcriber';

const RATE = 16000;
const tone = (seconds: number, level = 0.2) => Float32Array.from({ length: seconds * RATE }, (_, i) => level * Math.sin((2 * Math.PI * 220 * i) / RATE));
const quiet = (seconds: number) => Float32Array.from({ length: seconds * RATE }, (_, i) => 0.0005 * Math.sin(i * 1.3));

function feed(t: LiveTranscriber, audio: Float32Array) {
  for (let i = 0; i < audio.length; i += 1600) t.push(audio.subarray(i, i + 1600));
}

describe('LiveTranscriber', () => {
  it('cuts segments at pauses and transcribes each once more at its end', async () => {
    const seen: number[] = [];
    const updates: LiveTranscript[] = [];
    const t = new LiveTranscriber({
      transcribe: async (audio) => {
        seen.push(audio.length / RATE);
        return `seg${seen.length}`;
      },
      onUpdate: (u) => updates.push(u),
      partialEveryMs: 1e9,
    });
    feed(t, quiet(1));
    feed(t, tone(2));
    feed(t, quiet(1.5));
    feed(t, tone(1));
    const final = await t.stop();
    expect(final.segments).toEqual(['seg1', 'seg2']);
    // The first segment: 0.3 s before speech, 2 s of speech, and the 0.8 s pause that ended it.
    expect(seen[0]).toBeGreaterThan(2.9);
    expect(seen[0]).toBeLessThan(3.3);
    expect(updates.some((u) => u.speaking)).toBe(true);
    expect(final.speaking).toBe(false);
  });

  it('ignores quiet audio and blips shorter than 120 ms', async () => {
    let calls = 0;
    const t = new LiveTranscriber({ transcribe: async () => (calls++, 'x'), onUpdate: () => {} });
    feed(t, quiet(2));
    t.push(tone(0.06));
    feed(t, quiet(2));
    await t.stop();
    expect(calls).toBe(0);
  });

  it('cuts long speech at maxSegmentS', async () => {
    const lengths: number[] = [];
    const t = new LiveTranscriber({ transcribe: async (a) => (lengths.push(a.length / RATE), 'x'), onUpdate: () => {}, maxSegmentS: 5, partialEveryMs: 1e9 });
    feed(t, tone(12));
    await t.stop();
    expect(lengths.length).toBe(3);
    expect(Math.max(...lengths)).toBeLessThanOrEqual(5.4);
  });
});

describe('StreamResampler', () => {
  it('matches resampling the whole recording', () => {
    const input = Float32Array.from({ length: 48000 }, (_, i) => Math.sin(i * 0.05) * 0.3 + Math.sin(i * 0.31) * 0.1);
    const whole = resample(input, 48000, 16000);
    const r = new StreamResampler(48000, 16000);
    const parts: number[] = [];
    for (let i = 0; i < input.length; i += 4800) parts.push(...r.push(input.subarray(i, i + 4800)));
    for (let i = 100; i < parts.length - 100; i += 97) expect(parts[i]!).toBeCloseTo(whole[i]!, 5);
    expect(parts.length).toBeGreaterThan(15900);
  });
});
