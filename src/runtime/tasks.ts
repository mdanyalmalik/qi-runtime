// The requests a loaded model can serve, as one table shared by the client (main thread) and the worker. Each task
// has a request, the progress it streams, and a result; the client's `run(task, request, onProgress)` sends any of
// them through the same messages (protocol.ts: 'run', 'task-progress'), so adding a task never touches the
// client, the protocol or the worker's dispatcher. To add one:
//
//   1. its types here, in RuntimeTasks (and its crash-report step in TASK_STEPS if it isn't a reply);
//   2. its handler in worker/task-handlers.ts: which engine serves it and the engine method that does the work.
//
// Request objects travel whole (structured clone), so a pipeline-specific option is just a field of the request
// (each request type's `options`), read by the pipeline that understands it.

import type { ChatTurn, GenerationRequest, GenerationResult } from './contract';
import type { ImageGenerationProgress, ImageGenerationRequest, ImageGenerationResult } from './image/image-engine';
import type { SpeechGenerationProgress, SpeechGenerationRequest, SpeechGenerationResult } from './speech/speech-engine';
import type { TranscriptionRequest, TranscriptionResult } from './asr/asr-engine';
import type { RiskyStep } from './breadcrumbs';

export interface RuntimeTasks {
  /** A chat reply from the loaded chat model; progress is each new piece of text. */
  'chat.generate': { request: GenerationRequest; progress: string; result: GenerationResult };
  /** An image from the loaded image model; progress is each denoising step (with a preview on several-step runs). */
  'image.generate': { request: ImageGenerationRequest; progress: ImageGenerationProgress; result: ImageGenerationResult };
  /** Speech from the loaded speech model; progress hands over the audio a piece of text at a time. */
  'speech.generate': { request: SpeechGenerationRequest; progress: SpeechGenerationProgress; result: SpeechGenerationResult };
  /** Text from the loaded speech recognition model for 16 kHz mono audio; progress is the text so far. */
  'speech.transcribe': { request: TranscriptionRequest; progress: string; result: TranscriptionResult };
  /** How many tokens a conversation takes as the loaded chat model's prompt (no progress). */
  'chat.count-tokens': { request: { turns: ChatTurn[]; thinking?: boolean }; progress: never; result: { tokens: number; contextTokens: number } };
}

export type TaskName = keyof RuntimeTasks;
export type TaskRequest<K extends TaskName> = RuntimeTasks[K]['request'];
export type TaskProgress<K extends TaskName> = RuntimeTasks[K]['progress'];
export type TaskResult<K extends TaskName> = RuntimeTasks[K]['result'];

/** What a page killed during the task was doing (breadcrumbs.ts); a task not listed is a 'reply'. */
export const TASK_STEPS: Partial<Record<TaskName, RiskyStep>> = {
  'image.generate': 'image',
  'speech.generate': 'speech',
  'speech.transcribe': 'transcribe',
};

/** A running task: its result, and a way to stop it (the result then rejects with 'cancelled' (images, speech, transcription) or ends early (a chat reply: finishReason 'cancelled', the text so far)). */
export interface TaskHandle<R> {
  result: Promise<R>;
  cancel(): void;
}
