# Add a task (a new kind of request to an existing engine)

A task is a request a loaded model serves: `'chat.generate'`, `'speech.transcribe'`, … Every task travels the same way
(client `run()` → protocol `'run'` → worker `runTask()` → handler → engine, with progress back as `'task-progress'`),
so a new one never touches the client, the protocol or the worker's dispatcher.

## Extension points

1. `src/runtime/tasks.ts`: add the task to `RuntimeTasks` with its `request`, `progress` (`never` if none) and
   `result` types. If a page killed while it runs should be reported as something other than a reply, add it to
   `TASK_STEPS`.
2. `src/runtime/worker/task-handlers.ts`: add its handler: the `engine` whose loaded model serves it, the `busy`
   message, and `run(engines, request, context)` calling the engine. Send progress with `context.progress(value)`;
   pass `[buffer]` as the second argument to hand large arrays over instead of copying them.
3. The engine (`src/runtime/onnx/onnx-adapter.ts`, `speech/speech-engine.ts`, `asr/asr-engine.ts`,
   `image/image-engine.ts`): the method that does the work. Honour `cancel()` (check the engine's cancel flag
   between steps) and throw `RuntimeError`s with a code.
4. Optional: a typed convenience method on `RuntimeClient` that calls `this.run('your.task', …)`; and an entry in
   `src/index.ts` if a request or result type is new and public.

A request is copied to the worker whole (structured clone), so an option is just a field. Options that only one
pipeline understands go in `pipelineOptions` (requests) or `client.load(id, { pipelineOptions })` (loads) and need no type
change at all: the engine reads them (`engine.loadOptions` for loads).

## Worked example: `chat.count-tokens`

How many tokens a conversation takes as the loaded chat model's prompt.

- tasks.ts: `'chat.count-tokens': { request: { turns: ChatTurn[]; thinking?: boolean }; progress: never; result: { tokens: number; contextTokens: number } }`
- task-handlers.ts: `{ engine: 'chat', busy: '…', run: async (e, request) => e.chat.countTokens(request.turns, request.thinking) }`
- onnx-adapter.ts: `countTokens()` formats the turns with the model's prompt format and counts the ids.
- Use: `await client.run('chat.count-tokens', { turns }).result`.

## Acceptance checks

- A unit test with fake engines that the handler reaches the right engine method and forwards progress (see
  `src/runtime/worker/task-handlers.test.ts`; add your task to its table).
- Engine logic that can run without a GPU (tokenizing, scheduling, splitting audio) gets its own unit test against
  an independent reference.
- `node tools/smoke.mjs --model <a model of that engine>`: add a check for your task to `extraTasks()` in
  `tools/smoke/page.js`, so the smoke run exercises it in the browser, then run it.
- `npm test`, `npm run typecheck`: nothing else may change.

If your task needs a change to client.ts, protocol.ts or runtime.worker.ts's dispatcher, stop: that's a missing
capability of the transport, worth fixing there for every task.
