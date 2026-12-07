// Cohere Transcribe 2's decoder prompt (its processor's chat template): ▁ <|startofcontext|><|startoftranscript|>
// <|pnc|>, the transcript mode, then the language or <|unklang|> to detect it. Ids from cohere.json (the exporter's).

export interface CohereConfig {
  decoder_start_token_id: number;
  eos_token_id: number;
  /** The most positions a window's prompt and text may take. */
  max_length: number;
  prefix: number[];
  modes: Record<'verbatim' | 'clean', number>;
  languages: Record<string, number>;
  unknown_language: number;
}

/** 'verbatim' keeps fillers and repetitions, 'clean' drops them; a language outside the model's list is detected. */
export function coherePrompt(cfg: CohereConfig, language: string, mode: unknown): number[] {
  const transcript = mode === 'clean' ? 'clean' : 'verbatim';
  return [cfg.decoder_start_token_id, ...cfg.prefix, cfg.modes[transcript], cfg.languages[language] ?? cfg.unknown_language];
}
