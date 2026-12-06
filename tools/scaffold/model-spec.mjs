#!/usr/bin/env node
// Drafts a model spec (a registration: { task, spec }) for a Hugging Face repository whose files a built-in model's
// pipeline already runs: the "configuration only" case of docs/recipes/add-a-model.md.
//
//   node tools/scaffold/model-spec.mjs --like <built-in id> --repo <owner/name> [--revision <commit>] [--id <new id>]
//        [--name <display name>] [--map <built-in path>=<repo path> ...] [--out <file.json>]
//
// It copies the built-in model's spec, points it at the repository (pinned to a commit), and replaces every file
// entry by the repository's file of the same path (or the one --map names), with its real size and SHA-256 (from the
// Hugging Face API; small files without one are downloaded and hashed). Chat models also get their architecture
// numbers from the repository's config.json. Then it checks the result as the runtime will (validateModel) and lists
// what still needs a human: values copied from the built-in model that may not fit (see the printed notes).
//
// Needs the source build's dependencies (npm install) and network access to huggingface.co.

import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { createServer } from 'vite';

const { values } = parseArgs({
  options: {
    like: { type: 'string' },
    repo: { type: 'string' },
    revision: { type: 'string' },
    id: { type: 'string' },
    name: { type: 'string' },
    map: { type: 'string', multiple: true, default: [] },
    out: { type: 'string' },
  },
});
if (!values.like || !values.repo) {
  console.error('usage: model-spec.mjs --like <built-in id> --repo <owner/name> [--revision <commit>] [--id <id>] [--name <name>] [--map a=b ...] [--out file]');
  process.exit(2);
}

// The catalogues are TypeScript: load them through Vite's module runner (no build needed).
const vite = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'error', optimizeDeps: { noDiscovery: true } });
const { findAnyModel } = await vite.ssrLoadModule('/src/catalogue/index.ts');
const { validateModel } = await vite.ssrLoadModule('/src/catalogue/validate.ts');

const notes = [];
try {
  const like = findAnyModel(values.like);
  if (!like) throw new Error(`No built-in model "${values.like}"`);
  const api = `https://huggingface.co/api/models/${values.repo}`;
  const info = await json(`${api}${values.revision ? `/revision/${values.revision}` : ''}`);
  const revision = info.sha;
  const tree = await json(`${api}/tree/${revision}?recursive=1`);
  const files = new Map(tree.filter((e) => e.type === 'file').map((e) => [e.path, e]));
  const maps = new Map(values.map.map((m) => m.split('=')));

  const spec = structuredClone(like.spec);
  spec.id = values.id ?? values.repo.split('/')[1].toLowerCase().replace(/[^a-z0-9._-]+/g, '-');
  spec.name = values.name ?? values.repo.split('/')[1];
  spec.source = { host: 'huggingface', repo: values.repo, revision };
  delete spec.devOnly;
  delete spec.experiment;

  // Every file entry: the repository's file at the same (or mapped) path.
  const missing = [];
  const replace = async (value) => {
    if (Array.isArray(value)) {
      for (const v of value) await replace(v);
      return;
    }
    if (!value || typeof value !== 'object') return;
    if ('sha256' in value && 'path' in value) {
      const path = maps.get(value.path) ?? value.path;
      const entry = files.get(path);
      if (!entry) {
        missing.push(value.path);
        return;
      }
      value.path = path;
      value.sizeBytes = entry.lfs?.size ?? entry.size;
      value.sha256 = entry.lfs?.oid ?? (await hashFile(values.repo, revision, path));
      delete value.from;
      return;
    }
    for (const v of Object.values(value)) await replace(v);
  };
  await replace(spec);
  if (missing.length) notes.push(`not in ${values.repo} (map them with --map <path>=<repo path>, or remove them): ${missing.join(', ')}`);

  if (like.task === 'chat') {
    const config = files.has('config.json') ? await json(`https://huggingface.co/${values.repo}/resolve/${revision}/config.json`) : null;
    const text = config?.text_config ?? config;
    if (text) {
      const a = spec.architecture;
      a.layers = text.num_hidden_layers ?? a.layers;
      a.hiddenSize = text.hidden_size ?? a.hiddenSize;
      a.kvHeads = text.num_key_value_heads ?? text.num_attention_heads ?? a.kvHeads;
      a.headDim = text.head_dim ?? (text.hidden_size && text.num_attention_heads ? text.hidden_size / text.num_attention_heads : a.headDim);
      a.vocabSize = text.vocab_size ?? a.vocabSize;
      a.maxContextTokens = text.max_position_embeddings ?? a.maxContextTokens;
      const ctx = spec.generation.contextTokens;
      spec.generation.contextTokens = Math.min(ctx, a.maxContextTokens);
    } else notes.push('no config.json: architecture numbers are the built-in model’s; check them');
    notes.push('architecture.parameterCount, artifacts[].largestTensorBytes and computeOps are the built-in model’s (used only for speed and memory estimates); measure or estimate them');
    notes.push('promptFormat and generation are the built-in model’s: check the repository’s chat template and generation_config.json');
    spec.quality = { rank: 0, summary: '', scores: [] };
  }
  if (spec.pipeline) {
    const settings = [];
    const walk = (value, path) => {
      if (Array.isArray(value)) return value.forEach((v, i) => walk(v, `${path}[${i}]`));
      if (value && typeof value === 'object') {
        if ('sha256' in value) return;
        for (const [k, v] of Object.entries(value)) walk(v, `${path}.${k}`);
      } else if (!path.endsWith('.kind')) settings.push(`${path}=${JSON.stringify(value)}`);
    };
    walk(spec.pipeline, 'pipeline');
    if (settings.length) notes.push(`pipeline settings are the built-in model’s; compare them with the repository’s config: ${settings.join(', ')}`);
  }
  notes.push('licence, publisher and summary fields are the built-in model’s: replace them');

  const registration = { task: like.task, spec };
  let valid = true;
  try {
    validateModel(registration);
  } catch (err) {
    valid = false;
    notes.unshift(`INVALID as it stands:\n${err.message}`);
  }
  const text = JSON.stringify(registration, null, 2) + '\n';
  if (values.out) writeFileSync(values.out, text);
  else process.stdout.write(text);
  console.error(`${valid ? 'valid' : 'NOT valid'}: ${spec.id} from ${values.repo}@${revision} (like ${values.like})`);
  for (const n of notes) console.error(`- ${n}`);
  process.exitCode = valid ? 0 : 1;
} finally {
  await vite.close();
}

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function hashFile(repo, revision, path) {
  const response = await fetch(`https://huggingface.co/${repo}/resolve/${revision}/${path}`);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return createHash('sha256').update(Buffer.from(await response.arrayBuffer())).digest('hex');
}
