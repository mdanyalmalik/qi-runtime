// Live transcription from a stream of 16 kHz audio (e.g. microphone.ts): the audio is cut into segments at pauses
// (a simple energy-based voice detector), the segment being spoken is transcribed again about once a second for a
// running "partial" text, and each segment is transcribed once more when it ends, for its final text. Requests go one
// at a time (the runtime runs one), finals in order; a partial is skipped while another request is running.

import { ASR_SAMPLE_RATE } from './features';

export interface LiveTranscript {
  /** Final text of each finished segment. */
  segments: string[];
  /** The running text of the segment being spoken ('' between segments). */
  partial: string;
  /** Whether speech is being heard now. */
  speaking: boolean;
}

export interface LiveTranscriberOptions {
  /** Text for 16 kHz audio (e.g. the runtime client's transcribe). */
  transcribe: (audio: Float32Array) => Promise<string>;
  onUpdate: (transcript: LiveTranscript) => void;
  /** A transcription failed (the transcriber keeps going). */
  onError?: (err: unknown) => void;
  /** How often to refresh the partial text (ms). */
  partialEveryMs?: number;
  /** A pause this long ends a segment (ms). */
  silenceMs?: number;
  /** Segments are cut at this length (s); Whisper reads 30 s at most. */
  maxSegmentS?: number;
}

const FRAME = 480; // 30 ms
const PRE_ROLL_FRAMES = 10; // 300 ms kept before speech starts
const MIN_SPEECH_FRAMES = 4; // 120 ms of speech before a segment counts

export class LiveTranscriber {
  private readonly options: Required<Omit<LiveTranscriberOptions, 'onError'>> & Pick<LiveTranscriberOptions, 'onError'>;
  private readonly transcript: LiveTranscript = { segments: [], partial: '', speaking: false };
  /** Audio not yet split into frames. */
  private pending: number[] = [];
  private preRoll: Float32Array[] = [];
  private segment: Float32Array[] | null = null;
  private speechFrames = 0;
  private silentFrames = 0;
  private noiseFloor = 0.003;
  private queue: Promise<void> = Promise.resolve();
  /** Transcriptions queued or running. */
  private inFlight = 0;
  private lastPartial = 0;
  /** How long the last transcription took (ms): partials are spaced to at least 1.5 times it, so a slow model's
   * (Whisper Large: seconds per call) don't queue up ahead of a segment's final text. */
  private lastCallMs = 0;
  /** Bumped when a segment ends, so a late partial for it doesn't show. */
  private generation = 0;

  constructor(options: LiveTranscriberOptions) {
    this.options = { partialEveryMs: 1000, silenceMs: 800, maxSegmentS: 25, ...options };
  }

  get current(): LiveTranscript {
    return { ...this.transcript, segments: [...this.transcript.segments] };
  }

  push(chunk: Float32Array): void {
    for (const v of chunk) this.pending.push(v);
    while (this.pending.length >= FRAME) this.frame(Float32Array.from(this.pending.splice(0, FRAME)));
    if (this.segment && this.speechFrames >= MIN_SPEECH_FRAMES && this.inFlight === 0 && performance.now() - this.lastPartial >= Math.max(this.options.partialEveryMs, 1.5 * this.lastCallMs)) {
      this.partial();
    }
  }

  /** Ends the current segment (if any) and waits for every transcription to finish. */
  async stop(): Promise<LiveTranscript> {
    if (this.pending.length && this.segment) this.segment.push(Float32Array.from(this.pending));
    this.pending = [];
    this.endSegment();
    await this.queue;
    return this.current;
  }

  private frame(frame: Float32Array): void {
    let sum = 0;
    for (const v of frame) sum += v * v;
    const level = Math.sqrt(sum / FRAME);
    const threshold = Math.max(0.006, this.noiseFloor * 3);
    const speech = level > threshold;
    // The noise floor follows quiet frames (slowly up, quickly down).
    if (!speech) this.noiseFloor = level < this.noiseFloor ? this.noiseFloor * 0.9 + level * 0.1 : this.noiseFloor * 0.995 + level * 0.005;
    if (!this.segment) {
      this.preRoll.push(frame);
      if (this.preRoll.length > PRE_ROLL_FRAMES) this.preRoll.shift();
      if (speech) {
        this.segment = [...this.preRoll];
        this.preRoll = [];
        this.speechFrames = 1;
        this.silentFrames = 0;
        this.setSpeaking(true);
      }
      return;
    }
    this.segment.push(frame);
    if (speech) {
      this.speechFrames++;
      this.silentFrames = 0;
    } else {
      this.silentFrames++;
    }
    const seconds = (this.segment.length * FRAME) / ASR_SAMPLE_RATE;
    if (this.silentFrames * 30 >= this.options.silenceMs || seconds >= this.options.maxSegmentS) this.endSegment();
  }

  private setSpeaking(speaking: boolean): void {
    if (this.transcript.speaking === speaking) return;
    this.transcript.speaking = speaking;
    this.options.onUpdate(this.current);
  }

  private partial(): void {
    const audio = join(this.segment!);
    const generation = this.generation;
    this.lastPartial = performance.now();
    this.enqueue(async () => {
      const text = await this.options.transcribe(audio);
      if (generation !== this.generation) return;
      this.transcript.partial = text;
      this.options.onUpdate(this.current);
    });
  }

  private endSegment(): void {
    const segment = this.segment;
    this.segment = null;
    this.generation++;
    this.setSpeaking(false);
    if (!segment || this.speechFrames < MIN_SPEECH_FRAMES) {
      if (this.transcript.partial) {
        this.transcript.partial = '';
        this.options.onUpdate(this.current);
      }
      return;
    }
    const audio = join(segment);
    this.enqueue(async () => {
      const text = (await this.options.transcribe(audio)).trim();
      if (text) this.transcript.segments.push(text);
      this.transcript.partial = '';
      this.options.onUpdate(this.current);
    });
  }

  private enqueue(task: () => Promise<void>): void {
    this.inFlight++;
    this.queue = this.queue.then(async () => {
      const start = performance.now();
      try {
        await task();
        this.lastCallMs = performance.now() - start;
      } catch (err) {
        this.options.onError?.(err);
      } finally {
        this.inFlight--;
      }
    });
  }
}

function join(frames: Float32Array[]): Float32Array {
  const out = new Float32Array(frames.reduce((n, f) => n + f.length, 0));
  let at = 0;
  for (const f of frames) {
    out.set(f, at);
    at += f.length;
  }
  return out;
}
