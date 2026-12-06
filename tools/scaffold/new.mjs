#!/usr/bin/env node
// Starting points for extending the runtime (docs/recipes/). Writes new files only (never overwrites) and prints the
// edits to make by hand, with where they go.
//
//   node tools/scaffold/new.mjs task <name> <engine>          e.g. task speech.generate-batch speech
//   node tools/scaffold/new.mjs pipeline <engine> <kind>      e.g. pipeline transcribe wav2vec2
//   node tools/scaffold/new.mjs export <family>               e.g. export wav2vec2
//
// engine: chat | image | speech | transcribe

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const [what, a, b] = process.argv.slice(2);
const ENGINES = {
  chat: { dir: 'onnx', file: 'onnx/onnx-adapter.ts', catalogue: 'models.ts', union: 'ModelArchitecture' },
  image: { dir: 'image', file: 'image/image-engine.ts', catalogue: 'image-models.ts', union: 'ImagePipeline' },
  speech: { dir: 'speech', file: 'speech/speech-engine.ts', catalogue: 'speech-models.ts', union: 'SpeechPipeline' },
  transcribe: { dir: 'asr', file: 'asr/asr-engine.ts', catalogue: 'asr-models.ts', union: 'AsrPipeline' },
};

function create(path, text) {
  const full = join(root, path);
  if (existsSync(full)) {
    console.log(`exists, left as it is: ${path}`);
    return;
  }
  writeFileSync(full, text);
  console.log(`wrote ${path}`);
}

/** `file:line` of the first line matching `pattern`, for the printed checklist. */
function where(path, pattern) {
  const lines = readFileSync(join(root, path), 'utf8').split('\n');
  const i = lines.findIndex((l) => pattern.test(l));
  return `${path}:${i + 1}`;
}

const camel = (s) => s.replace(/[-._]+(\w)/g, (_, c) => c.toUpperCase());

if (what === 'task' && a && ENGINES[b]) {
  const engine = ENGINES[b];
  console.log(`Task "${a}" on the ${b} engine. Make these edits (docs/recipes/add-a-task.md):

1. ${where('src/runtime/tasks.ts', /^export interface RuntimeTasks/)}: add to RuntimeTasks
     '${a}': { request: /* … */; progress: /* … or never */; result: /* … */ };

2. ${where('src/runtime/worker/task-handlers.ts', /^export const TASK_HANDLERS/)}: add to TASK_HANDLERS
     '${a}': {
       engine: '${b}',
       busy: 'Something is already running.',
       run: (e, request, c) => e.${b}.${camel(a.split('.').at(-1))}(request, (p) => c.progress(p)),
     },

3. src/runtime/${engine.file}: the method ${camel(a.split('.').at(-1))}(request, onProgress), checking the cancel flag
   between steps and throwing RuntimeError with a code.

4. ${where('src/runtime/worker/task-handlers.test.ts', /const cases/)}: add the task to the cases table.

5. tools/smoke/page.js extraTasks(): a minimal browser check of the task for a ${b} model.

Checks: npm test && npm run typecheck && node tools/smoke.mjs --model <a ${b} model>`);
} else if (what === 'pipeline' && ENGINES[a] && b) {
  const engine = ENGINES[a];
  const mod = `src/runtime/${engine.dir}/${b}.ts`;
  create(
    mod,
    `// ${b}: the processing around the graphs that is particular to this pipeline (inputs from the request, outputs to the
// result). Keep it free of ONNX Runtime so it can be unit tested against the reference implementation's values.

/** Turns the request's input into the first graph's inputs. */
export function prepare(_input: Float32Array): Float32Array {
  throw new Error('${b}: prepare is not written yet');
}
`,
  );
  create(
    mod.replace(/\.ts$/, '.test.ts'),
    `import { describe, expect, it } from 'vitest';
import { prepare } from './${b}';
// Expected values come from the reference implementation (e.g. a script under tools/reference/ that runs the
// original model's processor and writes src/runtime/${engine.dir}/__fixtures__/${b}.json). Never edit them by hand.

describe('${b}', () => {
  it.todo('prepare matches the reference processor');
  it('exists', () => expect(typeof prepare).toBe('function'));
});
`,
  );
  console.log(`
Pipeline "${b}" on the ${a} engine. Make these edits (docs/recipes/add-a-pipeline.md):

1. ${where(`src/catalogue/${engine.catalogue}`, new RegExp(`^export (type|interface) ${engine.union}`))}: a member with kind: '${b}', its files and settings.
2. src/catalogue/${engine.catalogue}: a built-in spec of the new kind (devOnly until uploaded) in its list, so
   registrations of this kind can be checked (validate.ts learns kinds from the built-ins).
3. src/runtime/${engine.file}: load the graphs for kind '${b}' and run them (a case or branch on pipeline.kind),
   using ${mod}.
4. ${mod.replace(/\.ts$/, '.test.ts')}: replace the todo with tests against reference fixtures.
5. An exporter if the files don't exist yet: node tools/scaffold/new.mjs export ${b}

Checks: npm test && npm run typecheck && node tools/smoke.mjs --model <the built-in id>`);
} else if (what === 'export' && a) {
  create(
    `tools/export/export_${a.replace(/-/g, '_')}.py`,
    `"""${a} as ONNX graphs for ONNX Runtime Web (docs/recipes/add-an-export.md).

    tools/export/.venv/bin/python tools/export/export_${a.replace(/-/g, '_')}.py export SRC OUT
    tools/export/.venv/bin/python tools/export/export_${a.replace(/-/g, '_')}.py check SRC OUT [N]

\`export\` writes each graph (its own folder if over 2 GB), the tokenizer and configs. \`check\` runs the graphs on
ONNX Runtime's CPU and the reference implementation (transformers) on the same N evaluation items and prints both
metrics and how many outputs differ. Run under tools/export/guarded.sh.
"""

import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


class Graph(nn.Module):
    """One graph: the part of the model between two points the runtime feeds and reads."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        raise NotImplementedError


def load(src: Path):
    raise NotImplementedError('load the reference model (transformers) in float32, eval mode')


def export(src: Path, out: Path):
    model = load(src)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        raise NotImplementedError('torch.onnx.export each graph with named inputs/outputs and dynamic axes')


def check(src: Path, out: Path, items: int):
    raise NotImplementedError('reference vs ONNX Runtime CPU on the evaluation set; print both metrics')


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    cmd, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if cmd == 'export':
        export(src, out)
    elif cmd == 'check':
        check(src, out, int(sys.argv[4]) if len(sys.argv) > 4 else 50)
`,
  );
  console.log(`Then: quantize with tools/export/quantize_int4.py (choose by the check metric), upload, and pin the files in a spec.`);
} else {
  console.error('usage: new.mjs task <name> <engine> | pipeline <engine> <kind> | export <family>   (engine: chat|image|speech|transcribe)');
  process.exit(2);
}
