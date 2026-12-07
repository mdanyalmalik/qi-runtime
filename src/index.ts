// qi-runtime's public API: run models in a web page (WebGPU, or the CPU) with downloads, storage and recovery
// handled. Everything here is stable: it changes only with a new major version. Lower-level pieces (engines,
// tokenizers, ONNX Runtime) are in 'qi-runtime/experimental', which may change in any release.

// The client: load models, run tasks, watch status and storage.
export { RuntimeClient, getRuntimeClient, type GenerationHandle, type LoadOptions } from './runtime/client';
export type { RuntimeOptions } from './runtime/options';
export type { RuntimeTasks, TaskName, TaskRequest, TaskProgress, TaskResult, TaskHandle } from './runtime/tasks';
export type { CheckResult, DownloadPlan, ModelStorage, RuntimeStatus, StorageReport } from './runtime/worker/protocol';
export {
  RuntimeError,
  type ChatTurn,
  type CompatibilityReport,
  type FinishReason,
  type GenerationOptions,
  type GenerationRequest,
  type GenerationResult,
  type GenerationStats,
  type LifecycleState,
  type LoadProgress,
  type LoadResult,
  type LoadTimings,
  type PipelineOptions,
  type RuntimeErrorCode,
  type RuntimeErrorInfo,
} from './runtime/contract';
export type { ImageGenerationProgress, ImageGenerationRequest, ImageGenerationResult, ImageLoadOptions } from './runtime/image/image-engine';
// Image models' load options (ImageLoadOptions): LoRA adapters and the accelerator.
export type { LoraInput, LoraReport } from './runtime/image/lora';
export { ACCELERATORS, hasWebnn, recommendsWebnn, type Accelerator } from './runtime/onnx/webnn';
export type { SpeechGenerationProgress, SpeechGenerationRequest, SpeechGenerationResult } from './runtime/speech/speech-engine';
export type { TranscriptionRequest, TranscriptionResult } from './runtime/asr/asr-engine';

// Models: the built-in catalogues, and registering more.
export { validateModel, validateModels, ModelSpecError, type SpecIssue } from './catalogue/validate';
export type { ModelRegistration, ModelTask, SpecOf } from './catalogue/registry';
export { findAnyModel, modelIds, modelName, modelWeightBytes, type AnyModel } from './catalogue/index';
export { catalogue as CHAT_MODELS, findModel, type ArtifactFile, type ModelArchitecture, type ModelSpec, type OnnxArtifact, type Precision } from './catalogue/models';
export { SPEECH_MODELS, findSpeechModel, type SpeechModelSpec, type SpeechPipeline, type SpeechSettings, type SpeechVoice } from './catalogue/speech-models';
export { ASR_MODELS, findAsrModel, type AsrModelSpec, type AsrPipeline } from './catalogue/asr-models';
// The image models that run (the website's catalogue also lists previews of models that don't yet).
export {
  RUNNABLE_IMAGE_MODELS as IMAGE_MODELS,
  findImageModel,
  isRunnable,
  defaultImageSettings,
  type ImageModelSpec,
  type ImagePipeline,
  type ImageSettings,
} from './catalogue/image-models';
export { PROMPT_FORMAT_KINDS, type PromptFormatKind } from './tokenizer/prompt-format';

// Audio in and out.
export { encodeWav, encodeWavBytes, decodeWav, toMono, type AudioPieces, type DecodedWav } from './audio/wav';
export { resample, StreamResampler, ASR_SAMPLE_RATE } from './runtime/asr/features';
export { startMicrophone, type Microphone, type MicrophoneOptions } from './runtime/asr/microphone';
export { LiveTranscriber, type LiveTranscript, type LiveTranscriberOptions } from './runtime/asr/live-transcriber';

// Application data: IndexedDB stores of the application's own, apart from the runtime's.
export { defineDatabase, openDatabase, type Database, type StoreSchema } from './store/db';
