// Checks a model spec given at run time (an application's registerModels, a JSON file) before the runtime uses it,
// so a mistake is reported up front with the field it's in, not as a failed download or a wrong answer later.
//
// What each kind of model needs comes from the runtime itself: the prompt formats it builds, the architectures and
// pipelines it runs, and, for a pipeline, the parts every built-in model of that pipeline has. A pipeline the
// runtime doesn't run (a new architecture) can't be registered: it needs code (see docs/recipes/).

import { ALL_ASR_MODELS } from './asr-models';
import { ALL_IMAGE_MODELS } from './image-models';
import { ALL_MODELS } from './models';
import { ALL_SPEECH_MODELS } from './speech-models';
import type { ModelRegistration, ModelTask } from './registry';
import { PROMPT_FORMAT_KINDS } from '../tokenizer/prompt-format';

export interface SpecIssue {
  /** Where in the registration, e.g. `spec.artifacts[0].graph.sha256`. */
  path: string;
  message: string;
}

/** A registration the runtime can't use; `issues` lists every problem found. */
export class ModelSpecError extends Error {
  constructor(
    readonly modelId: string | undefined,
    readonly issues: SpecIssue[],
  ) {
    const head = `Model spec${modelId ? ` "${modelId}"` : ''} is invalid`;
    super(`${head}:\n${issues.map((i) => `  ${i.path}: ${i.message}`).join('\n')}`);
    this.name = 'ModelSpecError';
  }
}

const TASKS: readonly ModelTask[] = ['chat', 'image', 'speech', 'transcribe'];
const PRECISIONS = ['q4f16', 'q4', 'q8', 'q2f16', 'fp16', 'fp32'];
const CHAT_FAMILIES = [...new Set(ALL_MODELS.map((m) => m.architecture.family))];

/** Pipeline kind → the keys every built-in model of that kind has (what a registered one must have too). */
function requiredKeys(pipelines: readonly { kind: string }[]): Map<string, string[]> {
  const out = new Map<string, string[]>();
  for (const p of pipelines) {
    const keys = Object.keys(p);
    const seen = out.get(p.kind);
    out.set(p.kind, seen ? seen.filter((k) => keys.includes(k)) : keys);
  }
  return out;
}
const SPEECH_PIPELINES = requiredKeys(ALL_SPEECH_MODELS.map((m) => m.pipeline));
const ASR_PIPELINES = requiredKeys(ALL_ASR_MODELS.map((m) => m.pipeline));
const IMAGE_PIPELINES = requiredKeys(ALL_IMAGE_MODELS.flatMap((m) => (m.pipeline ? [m.pipeline] : [])));

class Checker {
  readonly issues: SpecIssue[] = [];

  fail(path: string, message: string): void {
    this.issues.push({ path, message });
  }

  object(value: unknown, path: string): value is Record<string, unknown> {
    if (typeof value === 'object' && value !== null && !Array.isArray(value)) return true;
    this.fail(path, `expected an object, got ${describe(value)}`);
    return false;
  }

  string(value: unknown, path: string, pattern?: RegExp, hint?: string): value is string {
    if (typeof value !== 'string' || value.length === 0) {
      this.fail(path, `expected a non-empty string, got ${describe(value)}`);
      return false;
    }
    if (pattern && !pattern.test(value)) {
      this.fail(path, `${JSON.stringify(value)} ${hint ?? `doesn't match ${pattern}`}`);
      return false;
    }
    return true;
  }

  optionalString(value: unknown, path: string): void {
    if (value !== undefined) this.string(value, path);
  }

  number(value: unknown, path: string, { integer = false, min = 0, exclusive = true } = {}): value is number {
    const ok = typeof value === 'number' && Number.isFinite(value) && (!integer || Number.isInteger(value)) && (exclusive ? value > min : value >= min);
    if (!ok) this.fail(path, `expected ${integer ? 'an integer' : 'a number'} ${exclusive ? '>' : '≥'} ${min}, got ${describe(value)}`);
    return ok;
  }

  oneOf<T extends string>(value: unknown, path: string, allowed: readonly T[]): value is T {
    if (typeof value === 'string' && (allowed as readonly string[]).includes(value)) return true;
    this.fail(path, `expected one of ${allowed.map((a) => JSON.stringify(a)).join(', ')}; got ${describe(value)}`);
    return false;
  }

  array(value: unknown, path: string, { nonEmpty = false } = {}): value is unknown[] {
    if (!Array.isArray(value)) {
      this.fail(path, `expected an array, got ${describe(value)}`);
      return false;
    }
    if (nonEmpty && value.length === 0) {
      this.fail(path, 'expected at least one entry');
      return false;
    }
    return true;
  }

  /** A file in the model's repository: its path, exact size and SHA-256 (downloads are checked against both). */
  file(value: unknown, path: string): void {
    if (!this.object(value, path)) return;
    this.string(value.path, `${path}.path`, /^(?!\/)(?!.*(^|\/)\.\.(\/|$))[^\\]+$/, 'must be a relative path inside the repository');
    this.number(value.sizeBytes, `${path}.sizeBytes`, { integer: true });
    this.string(value.sha256, `${path}.sha256`, /^[0-9a-f]{64}$/, 'must be 64 lowercase hexadecimal characters (the file’s SHA-256)');
    if (value.from !== undefined && this.object(value.from, `${path}.from`)) {
      this.string(value.from.repo, `${path}.from.repo`, REPO, 'must be "owner/name"');
      this.string(value.from.revision, `${path}.from.revision`);
      this.string(value.from.path, `${path}.from.path`);
    }
  }

  /** Every file anywhere under `value` (anything with a `sha256` or `sizeBytes` is taken for one). */
  files(value: unknown, path: string): number {
    if (Array.isArray(value)) return value.reduce((n: number, v, i) => n + this.files(v, `${path}[${i}]`), 0);
    if (typeof value !== 'object' || value === null) return 0;
    if ('sha256' in value || 'sizeBytes' in value) {
      this.file(value, path);
      return 1;
    }
    return Object.entries(value).reduce((n, [k, v]) => n + this.files(v, `${path}.${k}`), 0);
  }

  source(value: unknown, path: string): void {
    if (!this.object(value, path)) return;
    this.oneOf(value.host, `${path}.host`, ['huggingface'] as const);
    this.string(value.repo, `${path}.repo`, REPO, 'must be "owner/name"');
    this.string(value.revision, `${path}.revision`, /^[\w.-]+$/, 'must be a commit hash (or branch) without slashes');
  }

  pipeline(value: unknown, path: string, kinds: Map<string, string[]>): void {
    if (!this.object(value, path)) return;
    if (!this.oneOf(value.kind, `${path}.kind`, [...kinds.keys()])) {
      if (typeof value.kind === 'string') {
        this.fail(`${path}.kind`, 'a pipeline the runtime does not run needs new code, not a spec (docs/recipes/add-a-pipeline.md)');
      }
      return;
    }
    for (const key of kinds.get(value.kind)!) {
      if (!(key in value)) this.fail(`${path}.${key}`, `required by "${value.kind}" pipelines`);
    }
    if (this.files(value, path) === 0) this.fail(path, 'names no files');
  }
}

const REPO = /^[\w.-]+\/[\w.-]+$/;
const ID = /^[a-z0-9][a-z0-9._-]{0,99}$/i;

function describe(value: unknown): string {
  if (value === undefined) return 'nothing';
  if (value === null) return 'null';
  if (Array.isArray(value)) return 'an array';
  if (typeof value === 'string') return JSON.stringify(value.length > 40 ? `${value.slice(0, 40)}…` : value);
  return typeof value === 'object' ? 'an object' : `${typeof value} ${String(value)}`;
}

/** Built-in models' ids (any task, development-only ones too). Registered models can't replace built-in ones. */
const BUILT_IN_IDS = new Set([...ALL_MODELS, ...ALL_SPEECH_MODELS, ...ALL_ASR_MODELS, ...ALL_IMAGE_MODELS].map((m) => m.id));

function checkChat(c: Checker, s: Record<string, unknown>): void {
  c.string(s.publisher, 'spec.publisher');
  c.string(s.parameters, 'spec.parameters');
  c.string(s.license, 'spec.license');
  if (s.task !== 'chat') c.fail('spec.task', 'must be "chat" (the same as the registration’s task)');
  c.file(s.tokenizer, 'spec.tokenizer');
  if (c.object(s.architecture, 'spec.architecture')) {
    const a = s.architecture;
    c.oneOf(a.family, 'spec.architecture.family', CHAT_FAMILIES);
    for (const key of ['parameterCount', 'layers', 'hiddenSize', 'kvHeads', 'headDim', 'vocabSize', 'maxContextTokens']) {
      c.number(a[key], `spec.architecture.${key}`, { integer: true });
    }
  }
  if (c.object(s.promptFormat, 'spec.promptFormat')) {
    c.oneOf(s.promptFormat.kind, 'spec.promptFormat.kind', PROMPT_FORMAT_KINDS);
    if (c.array(s.promptFormat.stopTokens, 'spec.promptFormat.stopTokens', { nonEmpty: true })) {
      s.promptFormat.stopTokens.forEach((t, i) => c.string(t, `spec.promptFormat.stopTokens[${i}]`));
    }
  }
  if (c.object(s.generation, 'spec.generation')) {
    const g = s.generation;
    c.number(g.maxNewTokens, 'spec.generation.maxNewTokens', { integer: true });
    c.number(g.contextTokens, 'spec.generation.contextTokens', { integer: true });
    c.number(g.temperature, 'spec.generation.temperature', { exclusive: false });
    c.number(g.topP, 'spec.generation.topP');
    c.number(g.repetitionPenalty, 'spec.generation.repetitionPenalty');
    c.number(g.repetitionWindow, 'spec.generation.repetitionWindow', { integer: true, exclusive: false });
  }
  if (c.object(s.quality, 'spec.quality')) {
    c.number(s.quality.rank, 'spec.quality.rank', { exclusive: false });
    if (typeof s.quality.summary !== 'string') c.fail('spec.quality.summary', 'expected a string');
    c.array(s.quality.scores, 'spec.quality.scores');
  }
  if (!c.array(s.artifacts, 'spec.artifacts', { nonEmpty: true })) return;
  s.artifacts.forEach((artifact, i) => {
    const p = `spec.artifacts[${i}]`;
    if (!c.object(artifact, p)) return;
    c.string(artifact.id, `${p}.id`);
    c.oneOf(artifact.engine, `${p}.engine`, ['onnx-webgpu'] as const);
    c.oneOf(artifact.format, `${p}.format`, ['onnx'] as const);
    c.oneOf(artifact.precision, `${p}.precision`, PRECISIONS);
    if (c.array(artifact.requiredGpuFeatures, `${p}.requiredGpuFeatures`)) {
      artifact.requiredGpuFeatures.forEach((f, j) => c.string(f, `${p}.requiredGpuFeatures[${j}]`));
    }
    c.file(artifact.graph, `${p}.graph`);
    if (artifact.externalData !== undefined && c.array(artifact.externalData, `${p}.externalData`)) {
      artifact.externalData.forEach((f, j) => c.file(f, `${p}.externalData[${j}]`));
    }
    c.oneOf(artifact.kvCacheType, `${p}.kvCacheType`, ['float16', 'float32'] as const);
    c.number(artifact.largestTensorBytes, `${p}.largestTensorBytes`, { integer: true });
    c.number(artifact.computeOps, `${p}.computeOps`, { integer: true });
  });
}

function checkSpeech(c: Checker, s: Record<string, unknown>): void {
  c.string(s.publisher, 'spec.publisher');
  c.number(s.parameterCount, 'spec.parameterCount', { integer: true });
  c.oneOf(s.precision, 'spec.precision', PRECISIONS);
  c.number(s.sampleRate, 'spec.sampleRate', { integer: true });
  if (c.object(s.license, 'spec.license')) c.string(s.license.name, 'spec.license.name');
  c.source(s.source, 'spec.source');
  c.pipeline(s.pipeline, 'spec.pipeline', SPEECH_PIPELINES);
  if (c.array(s.voices, 'spec.voices')) {
    s.voices.forEach((v, i) => {
      if (c.object(v, `spec.voices[${i}]`)) c.string(v.id, `spec.voices[${i}].id`);
    });
    c.files(s.voices, 'spec.voices');
  }
  if (c.object(s.defaults, 'spec.defaults')) c.string(s.defaults.voice, 'spec.defaults.voice');
}

function checkAsr(c: Checker, s: Record<string, unknown>): void {
  c.string(s.publisher, 'spec.publisher');
  c.number(s.parameterCount, 'spec.parameterCount', { integer: true });
  c.oneOf(s.precision, 'spec.precision', PRECISIONS);
  if (c.object(s.license, 'spec.license')) c.string(s.license.name, 'spec.license.name');
  c.source(s.source, 'spec.source');
  c.pipeline(s.pipeline, 'spec.pipeline', ASR_PIPELINES);
  if (c.array(s.languages, 'spec.languages')) {
    // [code, name] pairs, e.g. ['en', 'English'].
    s.languages.forEach((l, i) => {
      if (!Array.isArray(l) || l.length !== 2 || typeof l[0] !== 'string' || typeof l[1] !== 'string') {
        c.fail(`spec.languages[${i}]`, `expected a [code, name] pair of strings, got ${describe(l)}`);
      }
    });
  }
}

function checkImage(c: Checker, s: Record<string, unknown>): void {
  c.string(s.publisher, 'spec.publisher');
  c.number(s.parameterCount, 'spec.parameterCount', { integer: true });
  c.string(s.sizeLabel, 'spec.sizeLabel', /^\d+ × \d+/, 'must start with "<width> × <height>"');
  c.number(s.rank, 'spec.rank', { exclusive: false });
  c.source(s.source, 'spec.source');
  c.pipeline(s.pipeline, 'spec.pipeline', IMAGE_PIPELINES);
  if (c.array(s.inputs, 'spec.inputs')) {
    s.inputs.forEach((input, i) => {
      if (c.object(input, `spec.inputs[${i}]`)) {
        c.string(input.id, `spec.inputs[${i}].id`);
        c.string(input.kind, `spec.inputs[${i}].kind`);
      }
    });
  }
}

/**
 * Checks a registration and returns it typed, or throws a ModelSpecError listing every problem (with the path of
 * each). `{ task, spec }`: `task` is what the model does ('chat', 'image', 'speech', 'transcribe'), `spec` the model
 * as the built-in catalogues describe theirs (ModelSpec, ImageModelSpec, SpeechModelSpec, AsrModelSpec).
 */
export function validateModel(input: unknown): ModelRegistration {
  const c = new Checker();
  if (!c.object(input, 'registration')) throw new ModelSpecError(undefined, c.issues);
  const id = typeof (input.spec as { id?: unknown } | undefined)?.id === 'string' ? ((input.spec as { id: string }).id) : undefined;
  if (!c.oneOf(input.task, 'task', TASKS) || !c.object(input.spec, 'spec')) throw new ModelSpecError(id, c.issues);
  const s = input.spec;
  if (c.string(s.id, 'spec.id', ID, 'must be letters, digits, ".", "_" or "-" (at most 100), starting with a letter or digit') && BUILT_IN_IDS.has(s.id)) {
    c.fail('spec.id', `"${s.id}" is a built-in model's id; choose another`);
  }
  c.string(s.name, 'spec.name');
  if (input.task === 'chat') {
    c.source(s.source, 'spec.source');
    checkChat(c, s);
  } else if (input.task === 'speech') checkSpeech(c, s);
  else if (input.task === 'transcribe') checkAsr(c, s);
  else checkImage(c, s);
  if (c.issues.length > 0) throw new ModelSpecError(id, c.issues);
  return input as unknown as ModelRegistration;
}

/** Checks several registrations; throws for the first invalid one, or for two with the same id. */
export function validateModels(inputs: readonly unknown[]): ModelRegistration[] {
  const out = inputs.map(validateModel);
  const seen = new Set<string>();
  for (const m of out) {
    if (seen.has(m.spec.id)) throw new ModelSpecError(m.spec.id, [{ path: 'spec.id', message: 'registered twice in one list' }]);
    seen.add(m.spec.id);
  }
  return out;
}
