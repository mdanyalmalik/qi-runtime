// Runs speech recognition models: 16 kHz mono audio in, text out (one call per piece of audio; live transcription
// calls it again as the audio grows, see live-transcriber.ts). One model loaded at a time, like the other engines.

import type { InferenceSession, Tensor } from 'onnxruntime-web/webgpu';
import { asrGraphs, asrModelFiles, type AsrModelSpec, type AsrPipeline } from '../../catalogue/asr-models';
import type { ArtifactFile } from '../../catalogue/models';
import { getGpuDevice } from '../../device/gpu';
import { BpeTokenizer } from '../../tokenizer/bpe-tokenizer';
import { RuntimeError, type PipelineOptions } from '../contract';
import type { ByteSource } from '../onnx/external-weights';
import { createGraphSession } from '../onnx/onnx-adapter';
import { getOrt } from '../onnx/ort-env';
import { ASR_SAMPLE_RATE, parakeetFeatures, speechWindows, WHISPER_FRAMES, WHISPER_SAMPLES, whisperFeatures } from './features';
import { coherePrompt, type CohereConfig } from './cohere-prompt';
import { joinText } from './join-text';
import { PieceDecoder } from './piece-decoder';
import { parseQwen3Asr, qwen3AsrPrompt } from './qwen3-asr-text';
import { fromHalf, toHalf } from '../image/schedulers';

export interface TranscriptionRequest {
  /** Mono audio at 16 kHz (resample.ts / features.ts `resample` for other rates). */
  audio: Float32Array;
  /** A language code from the model's list, or 'auto' (the default) to detect it where the model can. */
  language?: string;
  /**
   * Options only a particular pipeline reads (e.g. a decoding setting of one model family), passed through the
   * runtime untouched; pipelines ignore options they don't know. Cohere Transcribe 2 reads `transcriptMode`:
   * 'verbatim' (the default, as spoken) or 'clean' (fillers and repetitions left out).
   */
  pipelineOptions?: PipelineOptions;
}

export interface TranscriptionResult {
  text: string;
  /** The language transcribed (detected or given). */
  language: string;
  /** Seconds of audio. */
  seconds: number;
  timings: { featuresMs: number; encodeMs: number; decodeMs: number; totalMs: number; tokens: number };
}

export interface AsrFileSource {
  source(file: ArtifactFile): ByteSource;
  bytes(file: ArtifactFile): Uint8Array<ArrayBuffer>;
}

/** Token ids to text (the whole tokenizer where the prompt is tokenized too). */
type Decoder = { decode(ids: readonly number[], options?: { skipSpecialTokens?: boolean }): string };

interface Loaded {
  model: AsrModelSpec;
  sessions: Map<string, InferenceSession>;
  tokenizer: Decoder;
  /** Whisper's and Qwen3-ASR's full tokenizer. */
  bpe?: BpeTokenizer;
  json: Map<string, unknown>;
  gpu: boolean;
}

export class AsrEngine {
  private loaded: Loaded | null = null;
  private cancelRequested = false;

  get modelId(): string | null {
    return this.loaded?.model.id ?? null;
  }

  /** Pipeline-specific options the loaded model was loaded with (RuntimeClient.load's `options`). */
  loadOptions: PipelineOptions = {};

  async load(model: AsrModelSpec, files: AsrFileSource, processor: 'gpu' | 'cpu' = 'gpu', options: PipelineOptions = {}): Promise<{ sessionMs: number }> {
    this.loadOptions = options;
    await this.unload();
    const start = performance.now();
    let device: GPUDevice | null = null;
    if (processor === 'gpu') {
      try {
        device = await getGpuDevice();
      } catch (err) {
        throw new RuntimeError('load-failed', `The GPU could not be opened: ${message(err)}`, true);
      }
    }
    const pipeline = model.pipeline;
    const tokenizerJson = json(files, pipeline.tokenizer);
    const bpe = pipeline.kind === 'whisper' || pipeline.kind === 'qwen3-asr' ? BpeTokenizer.fromJSON(tokenizerJson) : undefined;
    const loaded: Loaded = {
      model,
      sessions: new Map(),
      tokenizer: bpe ?? new PieceDecoder(tokenizerJson),
      bpe,
      json: new Map(),
      gpu: device !== null,
    };
    try {
      for (const f of asrModelFiles(model).filter((f) => f.path.endsWith('.json'))) loaded.json.set(f.path, json(files, f));
      for (const [role, g] of Object.entries(asrGraphs(pipeline))) {
        const data = Object.fromEntries((g.data ?? []).map((f) => [f.path.slice(f.path.lastIndexOf('/') + 1), files.source(f)]));
        // The cross-attention keys and values and the decoder's cache stay on the GPU; only logits come back.
        // Parakeet's prediction and joint networks run once per frame on tiny inputs: faster on the CPU engine than
        // a GPU round trip per step.
        const onCpu = pipeline.kind === 'parakeet' && role !== 'encoder';
        const encoderDecoder = pipeline.kind === 'whisper' || pipeline.kind === 'moonshine' || pipeline.kind === 'cohere-asr';
        let gpuOutputs: string[] = [];
        if (device && encoderDecoder) gpuOutputs = role === 'encoder' ? crossNames(pipeline) : role === 'decoder' ? kvNames(pipeline, 'present') : [];
        // Its logits too: a prompt's are hundreds of MB, of which only the last position's are read.
        if (device && pipeline.kind === 'qwen3-asr' && role === 'lm') gpuOutputs = [...builderKvNames(pipeline.layers, 'present'), 'logits'];
        loaded.sessions.set(role, await createGraphSession(files.source(g.graph), onCpu ? null : device, data, gpuOutputs));
      }
      this.loaded = loaded;
    } catch (err) {
      await release(loaded);
      if (OUT_OF_MEMORY.test(message(err))) {
        throw new RuntimeError('out-of-memory', `There isn’t enough free GPU memory to run ${model.name} on this device (${message(err)})`, true);
      }
      throw new RuntimeError('load-failed', `The model could not be loaded on the ${processor === 'cpu' ? 'CPU' : 'GPU'}: ${message(err)}`, true);
    }
    return { sessionMs: performance.now() - start };
  }

  async unload(): Promise<void> {
    if (this.loaded) await release(this.loaded);
    this.loaded = null;
  }

  cancel(): void {
    this.cancelRequested = true;
  }

  /** Text for the audio; `onText` gets the text so far as it's written (for long audio). */
  async transcribe(request: TranscriptionRequest, onText?: (text: string) => void): Promise<TranscriptionResult> {
    const loaded = this.loaded;
    if (!loaded) throw new RuntimeError('not-loaded', 'No speech recognition model is loaded.');
    this.cancelRequested = false;
    const start = performance.now();
    const timings = { featuresMs: 0, encodeMs: 0, decodeMs: 0, totalMs: 0, tokens: 0 };
    let text = '';
    let language = request.language && request.language !== 'auto' ? request.language : '';
    // At most 30 s at a time (Whisper's window; the others' too, but Cohere's 35 s): longer audio goes window by window.
    const kind = loaded.model.pipeline.kind;
    const run: WindowRun = kind === 'whisper' ? whisperWindow : kind === 'moonshine' ? moonshineWindow : kind === 'qwen3-asr' ? qwenWindow : kind === 'cohere-asr' ? cohereWindow : parakeetWindow;
    const windowSamples = kind === 'cohere-asr' ? COHERE_SAMPLES : WHISPER_SAMPLES;
    // Windows end in pauses where the audio allows (speechWindows), so a word isn't split between two.
    for (const [from, to] of speechWindows(request.audio, windowSamples)) {
      const window = request.audio.subarray(from, to);
      const piece = await run(loaded, window, language, timings, () => this.cancelRequested, request.pipelineOptions ?? {});
      if (!language) language = piece.language;
      if (piece.text) {
        text = joinText(text, piece.text);
        onText?.(text);
      }
      if (this.cancelRequested) throw new RuntimeError('cancelled', 'Transcription was stopped.');
    }
    timings.totalMs = performance.now() - start;
    // Models that only ever transcribe one language report it; the others the one given or detected ('' if neither).
    const only = loaded.model.languages.length === 1 ? loaded.model.languages[0]![0] : '';
    return { text, language: language || only, seconds: request.audio.length / ASR_SAMPLE_RATE, timings };
  }
}

interface WhisperGeneration {
  decoder_start_token_id: number;
  eos_token_id: number;
  no_timestamps_token_id: number;
  lang_to_id: Record<string, number>;
  task_to_id: Record<string, number>;
  suppress_tokens: number[];
  begin_suppress_tokens: number[];
  max_length?: number;
}

/** The most tokens a window's text gets (Whisper's 448 positions, less the prefix). */
const WHISPER_MAX_TOKENS = 440;
/** Whisper's no-speech rule (transformers' defaults): probably silence, and the text it wrote is unlikely. */
const NO_SPEECH_THRESHOLD = 0.6;
const LOGPROB_THRESHOLD = -1;

async function whisperWindow(
  loaded: Loaded,
  audio: Float32Array,
  language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
): Promise<{ text: string; language: string }> {
  const ort = getOrt();
  const pipeline = loaded.model.pipeline as Extract<AsrPipeline, { kind: 'whisper' }>;
  const gen = loaded.json.get(pipeline.generation.path) as WhisperGeneration;
  const tokenizer = loaded.bpe!;
  const encoder = loaded.sessions.get('encoder')!;
  const decoder = loaded.sessions.get('decoder')!;
  if (rms(audio) < 1e-4) return { text: '', language };

  let t = performance.now();
  const features = whisperFeatures(audio, pipeline.mels);
  timings.featuresMs += performance.now() - t;
  t = performance.now();
  const cross = await encoder.run({ input_features: new ort.Tensor('float32', features, [1, pipeline.mels, WHISPER_FRAMES]) });
  timings.encodeMs += performance.now() - t;

  t = performance.now();
  const kv = new KvDecoder(decoder, pipeline, cross);
  const step = (ids: number[]) => kv.step(ids);
  const languageIds = new Map(Object.entries(gen.lang_to_id).map(([tag, id]) => [id, tag.slice(2, -2)]));
  const noSpeechId = tokenizer.addedTokenId('<|nospeech|>') ?? tokenizer.addedTokenId('<|nocaptions|>');

  let noSpeechProb = 0;
  let next: Float32Array;
  try {
    // <|startoftranscript|> first: its logits give the language (when detecting) and the chance of no speech.
    const sot = await step([gen.decoder_start_token_id]);
    if (noSpeechId !== undefined) noSpeechProb = softmaxAt(sot, noSpeechId);
    if (!language) {
      let best = -Infinity;
      for (const [id, code] of languageIds) {
        if (sot[id]! > best) {
          best = sot[id]!;
          language = code;
        }
      }
    }
    const languageId = gen.lang_to_id[`<|${language}|>`] ?? gen.lang_to_id['<|en|>']!;
    next = await step([languageId, gen.task_to_id.transcribe!, gen.no_timestamps_token_id]);

    const suppress = new Set(gen.suppress_tokens);
    const tokens: number[] = [];
    let logprob = 0;
    for (let i = 0; i < WHISPER_MAX_TOKENS && !cancelled(); i++) {
      const logits = next;
      for (const id of suppress) logits[id] = -Infinity;
      // No timestamps or other special tokens in the text (they follow <|endoftext|> in the vocabulary).
      for (let id = gen.eos_token_id + 1; id < logits.length; id++) logits[id] = -Infinity;
      if (i === 0) for (const id of gen.begin_suppress_tokens) logits[id] = -Infinity;
      const id = argmax(logits);
      logprob += Math.log(softmaxAt(logits, id));
      if (id === gen.eos_token_id) break;
      tokens.push(id);
      if (repeating(tokens)) break;
      next = await step([id]);
    }
    timings.tokens += tokens.length;
    const average = tokens.length ? logprob / (tokens.length + 1) : 0;
    if (noSpeechProb > NO_SPEECH_THRESHOLD && average < LOGPROB_THRESHOLD) return { text: '', language };
    return { text: tokenizer.decode(trimRepeats(tokens), { skipSpecialTokens: true }).trim(), language };
  } finally {
    kv.dispose();
    for (const tensor of Object.values(cross)) tensor.dispose();
    timings.decodeMs += performance.now() - t;
  }
}

/** Transcribes one window of audio (at most one model window long). */
type WindowRun = (
  loaded: Loaded,
  audio: Float32Array,
  language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
  options: PipelineOptions,
) => Promise<{ text: string; language: string }>;

/** Cohere Transcribe 2's window: 35 s (its feature extractor's max_audio_clip_s). */
const COHERE_SAMPLES = 35 * ASR_SAMPLE_RATE;


/**
 * Cohere Transcribe 2: the prompt (language or <|unklang|>, and the transcript mode: `pipelineOptions.transcriptMode`
 * 'verbatim', the default, keeps fillers and repetitions; 'clean' drops them), then greedy tokens to <|endoftext|>.
 */
async function cohereWindow(
  loaded: Loaded,
  audio: Float32Array,
  language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
  options: PipelineOptions,
): Promise<{ text: string; language: string }> {
  const ort = getOrt();
  const pipeline = loaded.model.pipeline as Extract<AsrPipeline, { kind: 'cohere-asr' }>;
  const cfg = loaded.json.get(pipeline.config.path) as CohereConfig;
  if (audio.length < 160 * 16 || rms(audio) < 1e-4) return { text: '', language };
  let t = performance.now();
  const { features, frames } = parakeetFeatures(audio);
  timings.featuresMs += performance.now() - t;
  t = performance.now();
  const cross = await loaded.sessions.get('encoder')!.run({ input_features: new ort.Tensor('float32', features, [1, frames, 128]) });
  timings.encodeMs += performance.now() - t;

  t = performance.now();
  const kv = new KvDecoder(loaded.sessions.get('decoder')!, pipeline, cross);
  try {
    const prompt = coherePrompt(cfg, language, options.transcriptMode);
    const tokens: number[] = [];
    let logits = await kv.step(prompt);
    for (let i = prompt.length; i < cfg.max_length && !cancelled(); i++) {
      const id = argmax(logits);
      if (id === cfg.eos_token_id) break;
      tokens.push(id);
      if (repeating(tokens)) break;
      logits = await kv.step([id]);
    }
    timings.tokens += tokens.length;
    return { text: loaded.tokenizer.decode(trimRepeats(tokens), { skipSpecialTokens: true }).trim(), language };
  } finally {
    kv.dispose();
    for (const tensor of Object.values(cross)) tensor.dispose();
    timings.decodeMs += performance.now() - t;
  }
}

/** Moonshine's audio frames (5 ms), its start and end tokens, and its cap on tokens per second of audio. */
const MOONSHINE_FRAME = 80;
const MOONSHINE_START = 1;
const MOONSHINE_END = 2;
const MOONSHINE_TOKENS_PER_SECOND = 6.5;

async function moonshineWindow(
  loaded: Loaded,
  audio: Float32Array,
  language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
): Promise<{ text: string; language: string }> {
  const ort = getOrt();
  const pipeline = loaded.model.pipeline as Extract<AsrPipeline, { kind: 'moonshine' }>;
  // Whole frames only, and at least a few (the encoder's convolutions need some input).
  const samples = Math.floor(audio.length / MOONSHINE_FRAME) * MOONSHINE_FRAME;
  if (samples < MOONSHINE_FRAME * 16 || rms(audio) < 1e-4) return { text: '', language: language || 'en' };
  let t = performance.now();
  const cross = await loaded.sessions.get('encoder')!.run({ input_values: new ort.Tensor('float32', audio.slice(0, samples), [1, samples]) });
  timings.encodeMs += performance.now() - t;
  t = performance.now();
  const kv = new KvDecoder(loaded.sessions.get('decoder')!, pipeline, cross);
  try {
    const tokens: number[] = [];
    const limit = Math.ceil((samples / ASR_SAMPLE_RATE) * MOONSHINE_TOKENS_PER_SECOND) + 10;
    let logits = await kv.step([MOONSHINE_START]);
    for (let i = 0; i < limit && !cancelled(); i++) {
      const id = argmax(logits);
      if (id === MOONSHINE_END) break;
      tokens.push(id);
      if (repeating(tokens)) break;
      logits = await kv.step([id]);
    }
    timings.tokens += tokens.length;
    return { text: loaded.tokenizer.decode(trimRepeats(tokens), { skipSpecialTokens: true }).trim(), language: 'en' };
  } finally {
    kv.dispose();
    for (const tensor of Object.values(cross)) tensor.dispose();
    timings.decodeMs += performance.now() - t;
  }
}

/**
 * A decoder with a KV cache of its own (past_* in, present_* out, kept on the GPU between steps) and fixed
 * cross-attention inputs: `step` runs tokens and returns the last position's logits.
 */
class KvDecoder {
  private past: Record<string, Tensor>;
  private readonly pastNames: string[];
  private readonly presentNames: string[];

  constructor(
    private readonly session: InferenceSession,
    shape: { layers: number; heads: number; headDim: number },
    private readonly cross: Record<string, Tensor>,
  ) {
    const ort = getOrt();
    this.pastNames = kvNames(shape, 'past');
    this.presentNames = kvNames(shape, 'present');
    this.past = Object.fromEntries(this.pastNames.map((n) => [n, new ort.Tensor('float32', new Float32Array(0), [1, shape.heads, 0, shape.headDim])]));
  }

  async step(ids: number[]): Promise<Float32Array> {
    const ort = getOrt();
    const out = await this.session.run({ input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]), ...this.cross, ...this.past });
    for (const tensor of Object.values(this.past)) tensor.dispose();
    this.past = Object.fromEntries(this.presentNames.map((n, i) => [this.pastNames[i]!, out[n]!]));
    const logits = out.logits!;
    const data = (await logits.getData()) as Float32Array;
    logits.dispose();
    const vocab = data.length / ids.length;
    return data.subarray(data.length - vocab);
  }

  dispose(): void {
    for (const tensor of Object.values(this.past)) tensor.dispose();
  }
}

/** A short run of tokens repeated three times at the end: a decoding loop (Whisper's hallucination on noise). */
function repeating(tokens: number[]): boolean {
  for (let n = 1; n <= 12; n++) {
    if (tokens.length < n * 4) break;
    let loop = true;
    for (let k = 1; k < 4 && loop; k++) {
      for (let j = 0; j < n; j++) {
        if (tokens[tokens.length - 1 - j] !== tokens[tokens.length - 1 - j - k * n]) {
          loop = false;
          break;
        }
      }
    }
    if (loop) return true;
  }
  return false;
}

/** Drops the repeats `repeating` stopped at, keeping one copy. */
function trimRepeats(tokens: number[]): number[] {
  for (let n = 1; n <= 12; n++) {
    if (tokens.length < n * 4) break;
    const tail = tokens.slice(-n);
    let end = tokens.length;
    while (end - n >= n && tokens.slice(end - 2 * n, end - n).every((v, j) => v === tail[j])) end -= n;
    if (end < tokens.length - n) return tokens.slice(0, end);
  }
  return tokens;
}


interface ParakeetConfig {
  blank_token_id: number;
  vocab_size: number;
  durations: number[];
  num_decoder_layers: number;
  decoder_hidden_size: number;
  max_symbols_per_step?: number;
}

async function parakeetWindow(
  loaded: Loaded,
  audio: Float32Array,
  _language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
): Promise<{ text: string; language: string }> {
  const ort = getOrt();
  const pipeline = loaded.model.pipeline as Extract<AsrPipeline, { kind: 'parakeet' }>;
  const cfg = loaded.json.get(pipeline.config.path) as ParakeetConfig;
  if (audio.length < 160 * 16 || rms(audio) < 1e-4) return { text: '', language: '' };
  let t = performance.now();
  const { features, frames } = parakeetFeatures(audio);
  timings.featuresMs += performance.now() - t;
  t = performance.now();
  const encoded = await loaded.sessions.get('encoder')!.run({ input_features: new ort.Tensor('float32', features, [1, frames, 128]) });
  const out = encoded.encoder_out!;
  const steps = out.dims[1]!;
  const width = out.dims[2]!;
  const frameData = (await out.getData()) as Float32Array;
  out.dispose();
  timings.encodeMs += performance.now() - t;

  t = performance.now();
  const decoder = loaded.sessions.get('decoder')!;
  const joint = loaded.sessions.get('joint')!;
  const stateDims = [cfg.num_decoder_layers, 1, cfg.decoder_hidden_size];
  let h: Tensor = new ort.Tensor('float32', new Float32Array(cfg.num_decoder_layers * cfg.decoder_hidden_size), stateDims);
  let c: Tensor = new ort.Tensor('float32', new Float32Array(cfg.num_decoder_layers * cfg.decoder_hidden_size), stateDims);
  const predict = async (token: number) => {
    const r = await decoder.run({ token: new ort.Tensor('int64', BigInt64Array.of(BigInt(token)), [1, 1]), h, c });
    h = r.h_out!;
    c = r.c_out!;
    return r.decoder_out!;
  };
  let predicted = await predict(cfg.blank_token_id);
  const tokens: number[] = [];
  const maxSymbols = cfg.max_symbols_per_step ?? 10;
  let symbols = 0;
  for (let frame = 0; frame < steps && !cancelled(); ) {
    const enc = new ort.Tensor('float32', frameData.slice(frame * width, (frame + 1) * width), [1, width]);
    const logits = (await joint.run({ encoder_frame: enc, decoder_out: predicted })).logits!.data as Float32Array;
    const token = argmax(logits.subarray(0, cfg.vocab_size));
    let step = cfg.durations[argmax(logits.subarray(cfg.vocab_size))]!;
    if (token === cfg.blank_token_id) {
      step = Math.max(step, 1);
      symbols = 0;
    } else {
      tokens.push(token);
      predicted = await predict(token);
      symbols++;
      if (step === 0 && symbols >= maxSymbols) {
        step = 1;
        symbols = 0;
      } else if (step > 0) {
        symbols = 0;
      }
    }
    frame += step;
  }
  timings.tokens += tokens.length;
  timings.decodeMs += performance.now() - t;
  return { text: loaded.tokenizer.decode(tokens, { skipSpecialTokens: true }).trim(), language: '' };
}

/** Qwen3-ASR's end tokens (<|endoftext|>, <|im_end|>) and audio chunking (1 s of 10 ms frames). */
const QWEN_END = new Set([151643, 151645]);
const QWEN_CHUNK = 100;
/** Prompt positions per pass. */
const QWEN_PREFILL = 256;

async function qwenWindow(
  loaded: Loaded,
  audio: Float32Array,
  language: string,
  timings: TranscriptionResult['timings'],
  cancelled: () => boolean,
): Promise<{ text: string; language: string }> {
  const ort = getOrt();
  const pipeline = loaded.model.pipeline as Extract<AsrPipeline, { kind: 'qwen3-asr' }>;
  if (rms(audio) < 1e-4) return { text: '', language };
  let t = performance.now();
  // Clips under 0.5 s are padded to it (the processor's min_length); frames of audio, then whole 1 s chunks.
  const length = Math.max(audio.length, 8000);
  const valid = Math.min(WHISPER_FRAMES, Math.ceil(length / 160));
  const frames = Math.ceil(valid / QWEN_CHUNK) * QWEN_CHUNK;
  const full = whisperFeatures(audio, 128);
  const features = new Float32Array(128 * frames);
  for (let m = 0; m < 128; m++) features.set(full.subarray(m * WHISPER_FRAMES, m * WHISPER_FRAMES + frames), m * frames);
  timings.featuresMs += performance.now() - t;
  t = performance.now();
  const encoded = await loaded.sessions.get('audio')!.run({
    input_features: new ort.Tensor('float32', features, [1, 128, frames]),
    valid_frames: new ort.Tensor('int64', BigInt64Array.of(BigInt(valid)), [1]),
  });
  const audioEmbeds = (await encoded.audio_embeds!.getData()) as Float32Array;
  const positions = encoded.audio_embeds!.dims[1]!;
  encoded.audio_embeds!.dispose();
  timings.encodeMs += performance.now() - t;

  t = performance.now();
  const width = pipeline.hidden;
  const embed = async (ids: number[]) => {
    const out = await loaded.sessions.get('embed')!.run({ input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]) });
    const data = (await out.embeds!.getData()) as Float32Array;
    out.embeds!.dispose();
    return data;
  };
  const { ids, audioStart } = qwen3AsrPrompt(loaded.bpe!, positions, language || undefined);
  const prompt = await embed(ids);
  prompt.set(audioEmbeds, audioStart * width);
  const lm = new EmbedsDecoder(loaded.sessions.get('lm')!, pipeline);
  try {
    const tokens: number[] = [];
    const limit = 40 + Math.ceil((audio.length / ASR_SAMPLE_RATE) * 8);
    // The prompt in slices, unread, then its last position on its own (the logits read).
    const last = ids.length - 1;
    for (let i = 0; i < last; i += QWEN_PREFILL) {
      const n = Math.min(QWEN_PREFILL, last - i);
      await lm.step(prompt.subarray(i * width, (i + n) * width), n, false);
    }
    let logits = (await lm.step(prompt.subarray(last * width), 1, true))!;
    for (let i = 0; i < limit && !cancelled(); i++) {
      const id = argmax(logits);
      if (QWEN_END.has(id)) break;
      tokens.push(id);
      if (repeating(tokens)) break;
      logits = (await lm.step(await embed([id]), 1, true))!;
    }
    timings.tokens += tokens.length;
    const parsed = parseQwen3Asr(loaded.bpe!.decode(trimRepeats(tokens)));
    return { text: parsed.text, language: language || parsed.language || '' };
  } finally {
    lm.dispose();
    timings.decodeMs += performance.now() - t;
  }
}

/**
 * ONNX Runtime GenAI's language model graph run from embeddings (inputs_embeds, attention_mask, float16
 * past_key_values.{i}.{key,value} → logits, present.{i}.*), the cache kept on the GPU.
 */
class EmbedsDecoder {
  private past: Record<string, Tensor>;
  private length = 0;
  private readonly pastNames: string[];
  private readonly presentNames: string[];

  constructor(
    private readonly session: InferenceSession,
    private readonly shape: { layers: number; kvHeads: number; headDim: number; hidden: number },
  ) {
    const ort = getOrt();
    this.pastNames = builderKvNames(shape.layers, 'past_key_values');
    this.presentNames = builderKvNames(shape.layers, 'present');
    this.past = Object.fromEntries(this.pastNames.map((n) => [n, new ort.Tensor('float16', new Uint16Array(0), [1, shape.kvHeads, 0, shape.headDim])]));
  }

  /** Runs `count` positions of embeddings ([count][hidden] float32); the last position's logits when `read`. */
  async step(embeds: Float32Array, count: number, read: boolean): Promise<Float32Array | null> {
    const ort = getOrt();
    const half = this.session.inputMetadata.find((m) => m.name === 'inputs_embeds');
    const asHalf = !half || !('type' in half) || half.type === 'float16';
    const input = asHalf ? new ort.Tensor('float16', toHalf(embeds), [1, count, this.shape.hidden]) : new ort.Tensor('float32', embeds, [1, count, this.shape.hidden]);
    const out = await this.session.run({
      inputs_embeds: input,
      attention_mask: new ort.Tensor('int64', new BigInt64Array(this.length + count).fill(1n), [1, this.length + count]),
      ...this.past,
    });
    for (const tensor of Object.values(this.past)) tensor.dispose();
    this.past = Object.fromEntries(this.presentNames.map((n, i) => [this.pastNames[i]!, out[n]!]));
    this.length += count;
    const logits = out.logits!;
    if (!read) {
      logits.dispose();
      return null;
    }
    const data = await logits.getData();
    logits.dispose();
    const values = data instanceof Uint16Array ? fromHalf(data) : (data as Float32Array);
    const vocab = values.length / count;
    return values.subarray(values.length - vocab);
  }

  dispose(): void {
    for (const tensor of Object.values(this.past)) tensor.dispose();
  }
}

function builderKvNames(layers: number, prefix: 'past_key_values' | 'present'): string[] {
  return Array.from({ length: layers }, (_, i) => [`${prefix}.${i}.key`, `${prefix}.${i}.value`]).flat();
}

function crossNames(pipeline: { layers: number }): string[] {
  return Array.from({ length: pipeline.layers }, (_, i) => [`cross_key.${i}`, `cross_value.${i}`]).flat();
}

function kvNames(pipeline: { layers: number }, prefix: 'past' | 'present'): string[] {
  return Array.from({ length: pipeline.layers }, (_, i) => [`${prefix}_key.${i}`, `${prefix}_value.${i}`]).flat();
}

function argmax(values: Float32Array): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i]! > values[best]!) best = i;
  return best;
}

/** softmax(values)[index], computed stably. */
function softmaxAt(values: Float32Array, index: number): number {
  let max = -Infinity;
  for (const v of values) if (v > max) max = v;
  let sum = 0;
  for (const v of values) sum += Math.exp(v - max);
  return Math.exp(values[index]! - max) / sum;
}

function rms(audio: Float32Array): number {
  let sum = 0;
  for (const v of audio) sum += v * v;
  return Math.sqrt(sum / Math.max(1, audio.length));
}

function json(files: AsrFileSource, file: ArtifactFile): unknown {
  return JSON.parse(new TextDecoder().decode(files.bytes(file)));
}

async function release(loaded: Loaded): Promise<void> {
  await Promise.all([...loaded.sessions.values()].map((s) => s.release().catch(() => {})));
  loaded.sessions.clear();
}

const OUT_OF_MEMORY = /out of memory|\bOOM\b|memory copy|allocat|GPUOutOfMemoryError/i;

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
