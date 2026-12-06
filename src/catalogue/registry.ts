// Models an application registers at run time, beside the built-in catalogues (models.ts, image-models.ts,
// speech-models.ts, asr-models.ts). The catalogues' find functions look here after their own lists, so a registered
// model loads, downloads, saves and reports storage exactly as a built-in one. Registration is checked first
// (validate.ts); this module only keeps the checked specs, in the page and, sent by the client, in the worker.
//
// Built-in lists (`catalogue`, SPEECH_MODELS…) don't include registered models: an app that shows a model list
// decides itself whether to add them.

import type { AsrModelSpec } from './asr-models';
import type { ImageModelSpec } from './image-models';
import type { ModelSpec } from './models';
import type { SpeechModelSpec } from './speech-models';

/** A model of any kind with what it does: the shape both registration and findAnyModel use. */
export type ModelRegistration =
  | { task: 'chat'; spec: ModelSpec }
  | { task: 'image'; spec: ImageModelSpec }
  | { task: 'speech'; spec: SpeechModelSpec }
  | { task: 'transcribe'; spec: AsrModelSpec };

export type ModelTask = ModelRegistration['task'];

const registered = new Map<string, ModelRegistration>();

/** Adds checked registrations (see validate.ts `validateModel`); a later one with the same id replaces the earlier. */
export function addRegistrations(models: readonly ModelRegistration[]): void {
  for (const m of models) registered.set(m.spec.id, m);
}

/** Every registered model, in registration order. */
export function registeredModels(): ModelRegistration[] {
  return [...registered.values()];
}

/** A registered model of this task, or undefined. */
export function findRegistered<T extends ModelTask>(task: T, id: string): SpecOf<T> | undefined {
  const m = registered.get(id);
  return m?.task === task ? (m.spec as unknown as SpecOf<T>) : undefined;
}

/** The spec type of a task's models. */
export type SpecOf<T extends ModelTask> = SpecByTask[T];

interface SpecByTask {
  chat: ModelSpec;
  image: ImageModelSpec;
  speech: SpeechModelSpec;
  transcribe: AsrModelSpec;
}

/** Forgets every registration (tests, and a worker given a new list). */
export function clearRegistrations(): void {
  registered.clear();
}
