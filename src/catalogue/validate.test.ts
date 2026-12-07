import { describe, expect, it } from 'vitest';
import { ALL_ASR_MODELS } from './asr-models';
import { ALL_IMAGE_MODELS, isRunnable } from './image-models';
import { ALL_MODELS } from './models';
import { ALL_SPEECH_MODELS } from './speech-models';
import { ModelSpecError, validateModel, validateModels } from './validate';

const renamed = <T extends { id: string }>(spec: T): T => ({ ...structuredClone(spec), id: `my-${spec.id}` });

function issues(input: unknown): string[] {
  try {
    validateModel(input);
  } catch (err) {
    if (err instanceof ModelSpecError) return err.issues.map((i) => i.path);
    throw err;
  }
  return [];
}

describe('validateModel', () => {
  // Built-in specs are the reference: each, under another id, must pass as a registration.
  it.each(ALL_MODELS.map((m) => [m.id, m] as const))('accepts chat model %s', (_, m) => {
    expect(issues({ task: 'chat', spec: renamed(m) })).toEqual([]);
  });
  it.each(ALL_SPEECH_MODELS.map((m) => [m.id, m] as const))('accepts speech model %s', (_, m) => {
    expect(issues({ task: 'speech', spec: renamed(m) })).toEqual([]);
  });
  it.each(ALL_ASR_MODELS.map((m) => [m.id, m] as const))('accepts speech recognition model %s', (_, m) => {
    expect(issues({ task: 'transcribe', spec: renamed(m) })).toEqual([]);
  });
  it.each(ALL_IMAGE_MODELS.filter(isRunnable).map((m) => [m.id, m] as const))('accepts image model %s', (_, m) => {
    expect(issues({ task: 'image', spec: renamed(m) })).toEqual([]);
  });

  const whisper = ALL_ASR_MODELS.find((m) => m.id === 'whisper-tiny')!;

  it('refuses a built-in id', () => {
    expect(issues({ task: 'transcribe', spec: whisper })).toEqual(['spec.id']);
  });

  it('names a bad file field', () => {
    const spec = renamed(whisper);
    (spec.pipeline as { encoder: { graph: { sha256: string } } }).encoder.graph.sha256 = 'abc';
    expect(issues({ task: 'transcribe', spec })).toEqual(['spec.pipeline.encoder.graph.sha256']);
  });

  it('names a missing file size', () => {
    const spec = renamed(ALL_MODELS.find((m) => m.id === 'qwen2.5-0.5b-instruct')!);
    delete (spec.artifacts[0]!.graph as { sizeBytes?: number }).sizeBytes;
    expect(issues({ task: 'chat', spec })).toEqual(['spec.artifacts[0].graph.sizeBytes']);
  });

  it('names a missing pipeline part', () => {
    const spec = renamed(whisper);
    delete (spec.pipeline as { decoder?: unknown }).decoder;
    expect(issues({ task: 'transcribe', spec })).toContain('spec.pipeline.decoder');
  });

  it('refuses a pipeline the runtime does not run, pointing at the recipe', () => {
    const spec = renamed(whisper);
    (spec.pipeline as { kind: string }).kind = 'wav2vec2';
    expect(() => validateModel({ task: 'transcribe', spec })).toThrow(/add-a-pipeline/);
  });

  it('refuses paths outside the repository', () => {
    const spec = renamed(whisper);
    (spec.pipeline as { encoder: { graph: { path: string } } }).encoder.graph.path = '../x.onnx';
    expect(issues({ task: 'transcribe', spec })).toEqual(['spec.pipeline.encoder.graph.path']);
  });

  it('refuses an unknown task and a missing spec', () => {
    expect(issues({ task: 'video', spec: {} })).toEqual(['task']);
    expect(issues({ task: 'chat' })).toEqual(['spec']);
    expect(issues(null)).toEqual(['registration']);
  });

  it('refuses the same id twice in one list', () => {
    const spec = renamed(whisper);
    expect(() => validateModels([{ task: 'transcribe', spec }, { task: 'transcribe', spec }])).toThrow(/twice/);
  });
});
