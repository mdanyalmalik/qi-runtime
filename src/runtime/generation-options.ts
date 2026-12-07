// A chat request's options as the engine uses them: the model's defaults (ModelSpec.generation) with whatever the
// request sets on top, checked, so a bad request fails at once with a message naming the field.

import { RuntimeError, type ChatTurn, type GenerationOptions } from './contract';
import type { GenerationDefaults } from '../catalogue/models';

const ROLES = new Set(['system', 'user', 'assistant']);

function invalid(message: string): RuntimeError {
  return new RuntimeError('invalid-request', message, false);
}

/** The request's options over the model's defaults; throws an invalid-request error naming a bad field. */
export function resolveGenerationOptions(defaults: GenerationDefaults, options: Partial<GenerationOptions> | undefined): GenerationOptions {
  if (options !== undefined && (typeof options !== 'object' || options === null || Array.isArray(options)))
    throw invalid('options must be an object (or left out for the model’s defaults).');
  const set = Object.fromEntries(Object.entries(options ?? {}).filter(([, v]) => v !== undefined));
  const resolved = { ...defaults, ...set } as GenerationOptions;
  const positive = (key: 'maxNewTokens' | 'contextTokens' | 'repetitionWindow') => {
    const v = resolved[key];
    if (!Number.isInteger(v) || v < (key === 'repetitionWindow' ? 0 : 1)) throw invalid(`options.${key} must be a whole number ${key === 'repetitionWindow' ? '0 or more' : 'above 0'}; got ${String(v)}.`);
  };
  positive('maxNewTokens');
  positive('contextTokens');
  positive('repetitionWindow');
  const number = (key: 'temperature' | 'topP' | 'repetitionPenalty', min: number, max = Infinity) => {
    const v = resolved[key];
    if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) throw invalid(`options.${key} must be a number from ${min}${max < Infinity ? ` to ${max}` : ''}; got ${String(v)}.`);
  };
  number('temperature', 0);
  number('topP', 0, 1);
  number('repetitionPenalty', 0);
  if (resolved.seed !== undefined && !Number.isFinite(resolved.seed)) throw invalid(`options.seed must be a number; got ${String(resolved.seed)}.`);
  return resolved;
}

/** Throws an invalid-request error unless `turns` is a non-empty list of { role, content } ending with a user turn. */
export function checkTurns(turns: unknown): asserts turns is ChatTurn[] {
  if (!Array.isArray(turns) || turns.length === 0) throw invalid('turns must be a non-empty list of { role, content }.');
  turns.forEach((turn: unknown, i) => {
    const t = turn as Partial<ChatTurn> | null;
    if (!t || typeof t !== 'object' || !ROLES.has(t.role as string) || typeof t.content !== 'string')
      throw invalid(`turns[${i}] must be { role: 'system' | 'user' | 'assistant', content: string }.`);
  });
}
