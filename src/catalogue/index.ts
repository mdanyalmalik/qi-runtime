// Any model in the catalogues by id, whatever it does: chat, image, speech, or speech recognition.

import { ASR_MODELS, asrModelBytes, findAsrModel, type AsrModelSpec } from './asr-models';
import { findImageModel, imageModelBytes, RUNNABLE_IMAGE_MODELS, type ImageModelSpec } from './image-models';
import { catalogue, findModel, weightBytes, type ModelSpec } from './models';
import { registeredModels } from './registry';
import { findSpeechModel, SPEECH_MODELS, speechModelBytes, type SpeechModelSpec } from './speech-models';

export type AnyModel =
  | { task: 'chat'; spec: ModelSpec }
  | { task: 'image'; spec: ImageModelSpec }
  | { task: 'speech'; spec: SpeechModelSpec }
  | { task: 'transcribe'; spec: AsrModelSpec };

export type ModelTask = AnyModel['task'];

export function findAnyModel(id: string): AnyModel | undefined {
  const chat = findModel(id);
  if (chat) return { task: 'chat', spec: chat };
  const image = findImageModel(id);
  if (image) return { task: 'image', spec: image };
  const speech = findSpeechModel(id);
  if (speech) return { task: 'speech', spec: speech };
  const asr = findAsrModel(id);
  if (asr) return { task: 'transcribe', spec: asr };
  return undefined;
}

/** The model's display name, or undefined for an unknown id. */
export function modelName(id: string): string | undefined {
  return findAnyModel(id)?.spec.name;
}

/** A model's weights (chat: its largest artifact; the others: all their files). */
export function modelWeightBytes(id: string): number {
  const model = findAnyModel(id);
  switch (model?.task) {
    case 'chat':
      return Math.max(0, ...model.spec.artifacts.map(weightBytes));
    case 'image':
      return imageModelBytes(model.spec);
    case 'speech':
      return speechModelBytes(model.spec);
    case 'transcribe':
      return asrModelBytes(model.spec);
    default:
      return 0;
  }
}

/** Every model id the runtime can load (built in and registered). */
export function modelIds(): string[] {
  return [...catalogue, ...SPEECH_MODELS, ...ASR_MODELS, ...RUNNABLE_IMAGE_MODELS, ...registeredModels().map((r) => r.spec)].map((m) => m.id);
}

/** Ids close to an unknown one (a missing suffix such as "-instruct", a typo), best first; at most three. */
export function similarModelIds(id: string): string[] {
  const want = id.toLowerCase();
  const scored = modelIds()
    .map((candidate) => {
      const c = candidate.toLowerCase();
      const score = c.startsWith(want) || want.startsWith(c) ? 0 : c.includes(want) || want.includes(c) ? 1 : 2 + editDistance(want, c) / Math.max(want.length, c.length);
      return { candidate, score };
    })
    .filter((s) => s.score < 2.35)
    .sort((a, b) => a.score - b.score || a.candidate.length - b.candidate.length);
  return scored.slice(0, 3).map((s) => s.candidate);
}

/** "Unknown model x" with the closest ids, for error messages. */
export function unknownModelText(id: string): string {
  const close = similarModelIds(id);
  return `Unknown model "${id}".${close.length ? ` Did you mean ${close.map((c) => `"${c}"`).join(', ')}?` : ''} The catalogues (CHAT_MODELS, SPEECH_MODELS, ASR_MODELS, IMAGE_MODELS) list every id.`;
}

function editDistance(a: string, b: string): number {
  let previous = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const row = [i];
    for (let j = 1; j <= b.length; j++) row[j] = Math.min(previous[j]! + 1, row[j - 1]! + 1, previous[j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
    previous = row;
  }
  return previous[b.length]!;
}
