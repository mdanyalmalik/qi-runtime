// Qwen3-ASR's prompt and output (transformers' Qwen3ASRProcessor.apply_transcription_request and its output parsing).

import { QWEN3_ASR_LANGUAGES } from '../../catalogue/asr-models';
import type { BpeTokenizer } from '../../tokenizer/bpe-tokenizer';

/** The token the audio encoder's outputs replace, one per audio position. */
export const QWEN3_ASR_AUDIO_TOKEN = '<|audio_pad|>';


/**
 * Prompt ids: an empty system turn, a user turn of `audioTokens` audio placeholders, and the assistant turn, prefilled
 * with "language <Name><asr_text>" when a language is given (the model then writes only the text).
 */
export function qwen3AsrPrompt(tokenizer: BpeTokenizer, audioTokens: number, language?: string): { ids: number[]; audioStart: number } {
  // Special tokens by id, text between them encoded (encode reads "<|…|>" as plain text).
  const parts = (...pieces: string[]) =>
    pieces.flatMap((p) => (/^<\|[a-z_]+\|>$|^<asr_text>$/.test(p) ? [tokenizer.specialTokenId(p)] : tokenizer.encode(p, { afterControl: true })));
  const before = parts('<|im_start|>', 'system\n', '<|im_end|>', '\n', '<|im_start|>', 'user\n', '<|audio_start|>');
  const pad = tokenizer.specialTokenId(QWEN3_ASR_AUDIO_TOKEN);
  const name = QWEN3_ASR_LANGUAGES.find(([code]) => code === language)?.[1];
  const after = parts('<|audio_end|>', '<|im_end|>', '\n', '<|im_start|>', 'assistant\n', ...(name ? [`language ${name}`, '<asr_text>'] : []));
  return { ids: [...before, ...new Array<number>(audioTokens).fill(pad), ...after], audioStart: before.length };
}

/** The transcript and the language the model named ("language English<asr_text>…"; "language None" for silence). */
export function parseQwen3Asr(text: string): { text: string; language?: string } {
  const marker = '<asr_text>';
  const at = text.indexOf(marker);
  if (at < 0) return { text: text.trim() };
  const head = text.slice(0, at).trim();
  const named = /^language\s+(.+)$/i.exec(head)?.[1]?.trim();
  const language = named && named.toLowerCase() !== 'none' ? QWEN3_ASR_LANGUAGES.find(([, n]) => n.toLowerCase() === named.toLowerCase())?.[0] : undefined;
  return { text: text.slice(at + marker.length).trim(), language };
}
