// Lower-level pieces of qi-runtime, for building pipelines the client doesn't offer: engines that run a loaded
// model's graphs, the tokenizers, audio features and ONNX Runtime itself. EXPERIMENTAL: any release may change or
// remove these. They run in whatever thread imports them (usually a worker of your own); unlike RuntimeClient, they
// don't download, save, or recover from crashes for you.

export { loadOrt, getOrt, ortBuild, ortHasWebGpu, chooseBuild, browserSignals, type Ort, type OrtBuild } from './runtime/onnx/ort-env';
export { AsrEngine, type AsrFileSource } from './runtime/asr/asr-engine';
export { SpeechEngine, type SpeechFileSource } from './runtime/speech/speech-engine';
export { ImageEngine, type ImageFileSource } from './runtime/image/image-engine';
export { OnnxWebGpuAdapter } from './runtime/onnx/onnx-adapter';
export { whisperFeatures, parakeetFeatures, melFilters, fft } from './runtime/asr/features';
export { BpeTokenizer } from './tokenizer/bpe-tokenizer';
export { createPromptFormatter, type PromptFormatter, type PromptFormatOptions } from './tokenizer/prompt-format';
export { ModelStore, artifactKey, type ArtifactRecord } from './store/model-store';
export { fetchArtifact, verifySha256, sha256Hex, ArtifactError } from './store/fetch-artifact';
export { probeDevice, type DeviceReport, type GpuReport } from './device/probe';
export { checkCompatibility } from './runtime/compatibility';
export { TASK_HANDLERS, type Engines, type EngineName, type TaskContext, type TaskHandler } from './runtime/worker/task-handlers';
export { artifactUrl, artifactFiles } from './catalogue/models';
