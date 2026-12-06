// Any model in the catalogues by id, whatever it does: chat, image, speech, or speech recognition.

import { asrModelBytes, findAsrModel, type AsrModelSpec } from './asr-models';
import { findImageModel, imageModelBytes, type ImageModelSpec } from './image-models';
import { findModel, weightBytes, type ModelSpec } from './models';
import { findSpeechModel, speechModelBytes, type SpeechModelSpec } from './speech-models';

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
