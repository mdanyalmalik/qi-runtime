// How the worker serves each task of tasks.ts: which engine runs it, and the call that does the work. The worker's
// dispatcher (runtime.worker.ts `runTask`) does the rest for every task alike: it checks a model of that engine is
// loaded and nothing else is running, marks the runtime busy, forwards progress, and routes Cancel to the engine.
//
// Adding a task: its types in tasks.ts, then one entry here. A new engine (a new kind of model) also needs its load
// path in runtime.worker.ts (see docs/recipes/add-a-pipeline.md).

import type { AsrEngine } from '../asr/asr-engine';
import type { ImageEngine } from '../image/image-engine';
import type { OnnxWebGpuAdapter } from '../onnx/onnx-adapter';
import type { SpeechEngine } from '../speech/speech-engine';
import type { TaskName, TaskProgress, TaskRequest, TaskResult } from '../tasks';

/** The worker's engines, one per kind of model (the registration's `task`). */
export interface Engines {
  chat: OnnxWebGpuAdapter;
  image: ImageEngine;
  speech: SpeechEngine;
  transcribe: AsrEngine;
}

export type EngineName = keyof Engines;

export interface TaskContext<K extends TaskName> {
  requestId: number;
  /** Sends progress to the page; `transfer` hands buffers over instead of copying them. */
  progress(value: TaskProgress<K>, transfer?: Transferable[]): void;
}

export interface TaskHandler<K extends TaskName> {
  /** The engine whose loaded model serves the task. */
  engine: EngineName;
  /** The error when a task is already running. */
  busy: string;
  run(engines: Engines, request: TaskRequest<K>, context: TaskContext<K>): Promise<TaskResult<K>>;
}

export const TASK_HANDLERS: { [K in TaskName]: TaskHandler<K> } = {
  'chat.generate': {
    engine: 'chat',
    busy: 'A response is already being generated.',
    run: (e, request, c) => e.chat.generate(request, (text) => c.progress(text)),
  },
  'image.generate': {
    engine: 'image',
    busy: 'An image is already being generated.',
    run: (e, request, c) => e.image.generate(request, (p) => c.progress(p)),
  },
  'speech.generate': {
    engine: 'speech',
    busy: 'Speech is already being generated.',
    run: (e, request, c) => e.speech.generate(request, (p) => c.progress(p, [p.audio.buffer])),
  },
  'speech.transcribe': {
    engine: 'transcribe',
    busy: 'A transcription is already running.',
    run: (e, request, c) => e.transcribe.transcribe(request, (text) => c.progress(text)),
  },
  'chat.count-tokens': {
    engine: 'chat',
    busy: 'A response is being generated.',
    run: async (e, request) => e.chat.countTokens(request.turns, request.thinking),
  },
};
