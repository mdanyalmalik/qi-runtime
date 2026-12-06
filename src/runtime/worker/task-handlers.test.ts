import { describe, expect, it } from 'vitest';
import { TASK_HANDLERS, type Engines } from './task-handlers';
import { TASK_STEPS, type TaskName } from '../tasks';

// Fake engines that record the calls they get: each task must reach its engine's method with the request, and its
// progress must reach the page.
function fakes() {
  const calls: string[] = [];
  const engine = (name: string, methods: Record<string, (...a: unknown[]) => unknown>) =>
    Object.fromEntries(Object.entries(methods).map(([m, fn]) => [m, (...a: unknown[]) => (calls.push(`${name}.${m}`), fn(...a))]));
  const engines = {
    chat: engine('chat', {
      generate: (_r, onDelta) => ((onDelta as (t: string) => void)('hi'), Promise.resolve({ text: 'hi' })),
      countTokens: () => ({ tokens: 7, contextTokens: 4096 }),
    }),
    image: engine('image', { generate: (_r, on) => ((on as (p: unknown) => void)({ step: 1 }), Promise.resolve({ width: 1 })) }),
    speech: engine('speech', {
      generate: (_r, on) => ((on as (p: unknown) => void)({ audio: new Float32Array(4) }), Promise.resolve({ sampleRate: 24000 })),
    }),
    transcribe: engine('transcribe', { transcribe: (_r, on) => ((on as (t: string) => void)('so far'), Promise.resolve({ text: 'done' })) }),
  } as unknown as Engines;
  return { engines, calls };
}

describe('TASK_HANDLERS', () => {
  const cases: [TaskName, string, unknown][] = [
    ['chat.generate', 'chat.generate', 'hi'],
    ['image.generate', 'image.generate', { step: 1 }],
    ['speech.generate', 'speech.generate', undefined],
    ['speech.transcribe', 'transcribe.transcribe', 'so far'],
    ['chat.count-tokens', 'chat.countTokens', undefined],
  ];
  it.each(cases)('%s runs %s and forwards its progress', async (task, call, firstProgress) => {
    const { engines, calls } = fakes();
    const progress: unknown[] = [];
    const transfers: (Transferable[] | undefined)[] = [];
    const handler = TASK_HANDLERS[task] as { run: (e: Engines, r: unknown, c: unknown) => Promise<unknown> };
    await handler.run(engines, {}, { requestId: 1, progress: (p: unknown, t?: Transferable[]) => (progress.push(p), transfers.push(t)) });
    expect(calls).toEqual([call]);
    if (firstProgress !== undefined) expect(progress[0]).toEqual(firstProgress);
    if (task === 'speech.generate') expect(transfers[0]).toHaveLength(1); // audio is handed over, not copied
  });

  it('covers every task, each with an engine', () => {
    expect(Object.keys(TASK_HANDLERS).sort()).toEqual(cases.map((c) => c[0]).sort());
    for (const h of Object.values(TASK_HANDLERS)) expect(['chat', 'image', 'speech', 'transcribe']).toContain(h.engine);
  });

  it('marks long-running kinds for crash reports', () => {
    expect(TASK_STEPS['speech.transcribe']).toBe('transcribe');
  });
});
