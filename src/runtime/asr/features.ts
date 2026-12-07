// Audio front ends for speech recognition: resampling to 16 kHz and the log-mel spectrogram Whisper (and Qwen3-ASR)
// read, computed as transformers' WhisperFeatureExtractor does (tests: features.test.ts against its output).

/** The rate every recognition model here reads. */
export const ASR_SAMPLE_RATE = 16000;

/** Whisper's window: 30 s of audio, 3000 frames of 10 ms. */
export const WHISPER_SAMPLES = 480000;
export const WHISPER_FRAMES = 3000;

/**
 * Where to cut audio longer than one window (`max` samples) so that cuts fall in pauses, not in words: each window
 * ends at the quietest 20 ms stretch of its last `search` samples (a hard cut at `max` would split the word
 * there). Returns [start, end) sample ranges covering the audio in order.
 */
export function speechWindows(audio: Float32Array, max: number = WHISPER_SAMPLES, search: number = 5 * ASR_SAMPLE_RATE): [number, number][] {
  const frame = Math.round(0.02 * ASR_SAMPLE_RATE);
  const out: [number, number][] = [];
  let start = 0;
  while (audio.length - start > max) {
    let best = start + max;
    let quietest = Infinity;
    for (let end = start + max; end - frame >= start + max - search; end -= frame) {
      let energy = 0;
      for (let i = end - frame; i < end; i++) energy += audio[i]! * audio[i]!;
      // Later cuts win ties: windows stay as long as they can.
      if (energy < quietest) {
        quietest = energy;
        best = end;
      }
    }
    out.push([start, best]);
    start = best;
  }
  out.push([start, audio.length]);
  return out;
}
const N_FFT = 400;
const HOP = 160;

/**
 * Resamples mono audio with a windowed-sinc filter (16 taps each side, cut off below the lower Nyquist rate): good
 * enough for speech, where the microphone's rate isn't already 16 kHz.
 */
export function resample(input: Float32Array, fromRate: number, toRate: number = ASR_SAMPLE_RATE): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const length = Math.floor(input.length / ratio);
  const out = new Float32Array(length);
  // Cut-off as a fraction of the input rate's Nyquist frequency, a little under the output's.
  const cutoff = Math.min(1, 1 / ratio) * 0.95;
  const taps = Math.ceil(16 * Math.max(1, ratio));
  for (let i = 0; i < length; i++) {
    const t = i * ratio;
    const center = Math.floor(t);
    let sum = 0;
    let weight = 0;
    for (let j = center - taps + 1; j <= center + taps; j++) {
      if (j < 0 || j >= input.length) continue;
      const x = t - j;
      const s = x === 0 ? cutoff : Math.sin(Math.PI * cutoff * x) / (Math.PI * x);
      const w = 0.5 + 0.5 * Math.cos((Math.PI * x) / (taps + 1));
      sum += input[j]! * s * w;
      weight += s * w;
    }
    out[i] = weight !== 0 ? sum / weight : 0;
  }
  return out;
}

/**
 * `resample` for audio that arrives in chunks: keeps enough of the input to filter across chunk edges, so the output
 * is the same as resampling the whole recording at once (up to the last few samples, which wait for the next chunk).
 */
export class StreamResampler {
  private buffer = new Float32Array(0);
  /** Input position (in `buffer`) of the next output sample. */
  private position = 0;
  private readonly ratio: number;
  private readonly taps: number;
  private readonly cutoff: number;

  constructor(fromRate: number, toRate: number = ASR_SAMPLE_RATE) {
    this.ratio = fromRate / toRate;
    this.cutoff = Math.min(1, 1 / this.ratio) * 0.95;
    this.taps = Math.ceil(16 * Math.max(1, this.ratio));
  }

  push(chunk: Float32Array): Float32Array {
    const joined = new Float32Array(this.buffer.length + chunk.length);
    joined.set(this.buffer);
    joined.set(chunk, this.buffer.length);
    const out: number[] = [];
    while (Math.floor(this.position) + this.taps < joined.length) {
      const t = this.position;
      const center = Math.floor(t);
      let sum = 0;
      let weight = 0;
      for (let j = center - this.taps + 1; j <= center + this.taps; j++) {
        if (j < 0) continue;
        const x = t - j;
        const s = x === 0 ? this.cutoff : Math.sin(Math.PI * this.cutoff * x) / (Math.PI * x);
        const w = 0.5 + 0.5 * Math.cos((Math.PI * x) / (this.taps + 1));
        sum += joined[j]! * s * w;
        weight += s * w;
      }
      out.push(weight !== 0 ? sum / weight : 0);
      this.position += this.ratio;
    }
    // Keep what the next outputs still need (taps before the next position).
    const keep = Math.max(0, Math.floor(this.position) - this.taps);
    this.buffer = joined.slice(keep);
    this.position -= keep;
    return Float32Array.from(out);
  }
}

/** Triangular mel filters with Slaney's mel scale and area normalization, as [bins][mels] (librosa's defaults). */
export function melFilters(mels: number, nFft: number = N_FFT, sampleRate: number = ASR_SAMPLE_RATE, fMin = 0, fMax = sampleRate / 2): Float32Array[] {
  const toMel = (f: number) => (f < 1000 ? (3 * f) / 200 : 15 + (Math.log(f / 1000) * 27) / Math.log(6.4));
  const toHz = (m: number) => (m < 15 ? (200 * m) / 3 : 1000 * Math.exp((Math.log(6.4) * (m - 15)) / 27));
  const bins = nFft / 2 + 1;
  const lo = toMel(fMin);
  const hi = toMel(fMax);
  const points = Array.from({ length: mels + 2 }, (_, i) => toHz(lo + ((hi - lo) * i) / (mels + 1)));
  const filters = Array.from({ length: bins }, () => new Float32Array(mels));
  for (let b = 0; b < bins; b++) {
    const f = (b * sampleRate) / 2 / (bins - 1);
    for (let m = 0; m < mels; m++) {
      const down = (f - points[m]!) / (points[m + 1]! - points[m]!);
      const up = (points[m + 2]! - f) / (points[m + 2]! - points[m + 1]!);
      const norm = 2 / (points[m + 2]! - points[m]!);
      filters[b]![m] = Math.max(0, Math.min(down, up)) * norm;
    }
  }
  return filters;
}

/**
 * Whisper's input features for up to 30 s of 16 kHz audio (longer is cut): the audio padded with silence to 30 s,
 * a 400-point STFT (periodic Hann window, reflect-padded at the edges) every 160 samples, power through `mels` mel
 * filters, log10, floored 8 below the maximum, scaled as (x + 4) / 4. Returns [mels][3000], row-major.
 */
export function whisperFeatures(audio: Float32Array, mels: number): Float32Array {
  const padded = new Float32Array(WHISPER_SAMPLES);
  padded.set(audio.subarray(0, WHISPER_SAMPLES));
  const filters = melFiltersCached(mels);
  const window = hann(N_FFT);
  const half = N_FFT / 2;
  const bins = half + 1;
  const out = new Float32Array(mels * WHISPER_FRAMES);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(bins);
  let max = -Infinity;
  // Frames that only see the silence padding have no energy: log10 of the floor, without an FFT.
  const audible = Math.min(WHISPER_FRAMES, Math.ceil((Math.min(audio.length, WHISPER_SAMPLES) + half) / HOP) + 1);
  if (audible < WHISPER_FRAMES) {
    for (let m = 0; m < mels; m++) out.fill(-10, m * WHISPER_FRAMES + audible, (m + 1) * WHISPER_FRAMES);
    max = -10;
  }
  for (let frame = 0; frame < audible; frame++) {
    const start = frame * HOP - half;
    for (let n = 0; n < N_FFT; n++) {
      re[n] = reflect(padded, start + n) * window[n]!;
      im[n] = 0;
    }
    fft(re, im);
    for (let b = 0; b < bins; b++) power[b] = re[b]! * re[b]! + im[b]! * im[b]!;
    for (let m = 0; m < mels; m++) {
      let sum = 0;
      for (let b = 0; b < bins; b++) sum += filters[b]![m]! * power[b]!;
      const v = Math.log10(Math.max(sum, 1e-10));
      out[m * WHISPER_FRAMES + frame] = v;
      if (v > max) max = v;
    }
  }
  const floor = max - 8;
  for (let i = 0; i < out.length; i++) out[i] = (Math.max(out[i]!, floor) + 4) / 4;
  return out;
}

/**
 * Parakeet's input features (NVIDIA NeMo's, as transformers' ParakeetFeatureExtractor computes them): pre-emphasis
 * (0.97), a 512-point STFT every 160 samples with a 400-sample symmetric Hann window in its middle (zero-padded at the
 * edges), power through 128 Slaney mel filters, natural log (+2⁻²⁴), then each band normalized to zero mean and unit
 * deviation over the clip. Returns [frames][128], row-major, frames = samples / 160 (whole frames). Cohere Transcribe 2
 * reads the same features (CohereAsrFeatureExtractor, without its 1e-5 dither).
 */
export function parakeetFeatures(audio: Float32Array): { features: Float32Array; frames: number } {
  const mels = 128;
  const nFft = 512;
  const win = 400;
  const frames = Math.floor(audio.length / HOP);
  const emphasized = new Float32Array(audio.length);
  for (let i = 0; i < audio.length; i++) emphasized[i] = i === 0 ? audio[0]! : audio[i]! - 0.97 * audio[i - 1]!;
  const filters = parakeetFilters();
  const window = new Float64Array(nFft);
  const offset = (nFft - win) / 2;
  for (let i = 0; i < win; i++) window[offset + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (win - 1));
  const out = new Float32Array(frames * mels);
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const bins = nFft / 2 + 1;
  const power = new Float64Array(bins);
  for (let frame = 0; frame < frames; frame++) {
    const start = frame * HOP - nFft / 2;
    for (let n = 0; n < nFft; n++) {
      const i = start + n;
      re[n] = i >= 0 && i < emphasized.length ? emphasized[i]! * window[n]! : 0;
      im[n] = 0;
    }
    fft(re, im);
    for (let b = 0; b < bins; b++) power[b] = re[b]! * re[b]! + im[b]! * im[b]!;
    for (let m = 0; m < mels; m++) {
      let sum = 0;
      for (let b = 0; b < bins; b++) sum += filters[b]![m]! * power[b]!;
      out[frame * mels + m] = Math.log(sum + 2 ** -24);
    }
  }
  // Per band: zero mean, unit (sample) deviation over the frames.
  for (let m = 0; m < mels; m++) {
    let mean = 0;
    for (let f = 0; f < frames; f++) mean += out[f * mels + m]!;
    mean /= Math.max(1, frames);
    let variance = 0;
    for (let f = 0; f < frames; f++) variance += (out[f * mels + m]! - mean) ** 2;
    const std = Math.sqrt(variance / Math.max(1, frames - 1));
    for (let f = 0; f < frames; f++) out[f * mels + m] = (out[f * mels + m]! - mean) / (std + 1e-5);
  }
  return { features: out, frames };
}

let parakeetFilterCache: Float32Array[] | null = null;
function parakeetFilters(): Float32Array[] {
  return (parakeetFilterCache ??= melFilters(128, 512));
}

const filterCache = new Map<number, Float32Array[]>();
function melFiltersCached(mels: number): Float32Array[] {
  let f = filterCache.get(mels);
  if (!f) filterCache.set(mels, (f = melFilters(mels)));
  return f;
}

function hann(n: number): Float64Array {
  const w = new Float64Array(n);
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
  return w;
}

/** x[i] with reflection at both ends (numpy's "reflect": the edge sample isn't repeated). */
function reflect(x: Float32Array, i: number): number {
  const n = x.length;
  if (i < 0) i = -i;
  if (i >= n) i = 2 * (n - 1) - i;
  return x[i]!;
}

/**
 * In-place complex FFT for any length made of factors 2, 3, 4 and 5 (Whisper's 400, Parakeet's 512): recursive
 * decimation in time, one plan per length.
 */
export function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  let plan = plans.get(n);
  if (!plan) plans.set(n, (plan = makePlan(n)));
  const outRe = plan.scratchRe;
  const outIm = plan.scratchIm;
  transform(re, im, 0, 1, n, outRe, outIm, 0, plan, 0);
  re.set(outRe);
  im.set(outIm);
}

interface Plan {
  factors: number[];
  cos: Float64Array;
  sin: Float64Array;
  scratchRe: Float64Array;
  scratchIm: Float64Array;
}
const plans = new Map<number, Plan>();

function makePlan(n: number): Plan {
  const factors: number[] = [];
  let m = n;
  for (const p of [4, 2, 3, 5]) {
    while (m % p === 0) {
      factors.push(p);
      m /= p;
    }
  }
  if (m !== 1) throw new Error(`fft: length ${n} has a factor other than 2, 3 and 5`);
  const cos = new Float64Array(n);
  const sin = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    cos[k] = Math.cos((-2 * Math.PI * k) / n);
    sin[k] = Math.sin((-2 * Math.PI * k) / n);
  }
  return { factors, cos, sin, scratchRe: new Float64Array(n), scratchIm: new Float64Array(n) };
}

/** DFT of x[offset + stride·j], j < n, into out[outOffset .. outOffset + n). */
function transform(
  xr: Float64Array,
  xi: Float64Array,
  offset: number,
  stride: number,
  n: number,
  or: Float64Array,
  oi: Float64Array,
  outOffset: number,
  plan: Plan,
  depth: number,
): void {
  if (n === 1) {
    or[outOffset] = xr[offset]!;
    oi[outOffset] = xi[offset]!;
    return;
  }
  const p = plan.factors[depth]!;
  const m = n / p;
  // Sub-transforms of the p decimated sequences, side by side in the output.
  for (let r = 0; r < p; r++) transform(xr, xi, offset + r * stride, stride * p, m, or, oi, outOffset + r * m, plan, depth + 1);
  // Combine: X[k + m·q] = Σ_r W_n^{r(k + m·q)} · Y_r[k]. Twiddles from the full-length table (n divides its length).
  const full = plan.cos.length;
  const step = full / n;
  const tr = new Float64Array(p);
  const ti = new Float64Array(p);
  for (let k = 0; k < m; k++) {
    for (let r = 0; r < p; r++) {
      tr[r] = or[outOffset + r * m + k]!;
      ti[r] = oi[outOffset + r * m + k]!;
    }
    for (let q = 0; q < p; q++) {
      const kk = k + m * q;
      let sr = 0;
      let si = 0;
      for (let r = 0; r < p; r++) {
        const idx = ((r * kk) % n) * step;
        const c = plan.cos[idx]!;
        const s = plan.sin[idx]!;
        sr += tr[r]! * c - ti[r]! * s;
        si += tr[r]! * s + ti[r]! * c;
      }
      or[outOffset + kk] = sr;
      oi[outOffset + kk] = si;
    }
  }
}
