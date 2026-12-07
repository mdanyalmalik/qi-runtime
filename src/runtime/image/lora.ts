// LoRA adapters for image models: low-rank updates to the denoiser's linear layers (y = W·x + scale · up·(down·x)),
// added to the graph as it loads (external-weights.ts addLowRankBranches). The base weights are untouched, so it works
// on 4-bit layers (MatMulNBits) as well as float ones, and the adapter costs only its own small matrices.
//
// Adapters come as .safetensors in the common layouts: PEFT/diffusers (`transformer.<module>.lora_A.weight`,
// `lora_B`), kohya (`lora_unet_<module with underscores>.lora_down.weight`, `lora_up`, `alpha`) and ComfyUI's
// (`diffusion_model.<module>.lora_A.weight`). Layers are found by the module path in the graph's node names
// (`/down_blocks.0/attentions.0/…/to_q/MatMul`), which exports from PyTorch keep; graphs whose node names don't carry
// it (some third-party exports) can't take adapters. Our FLUX.2 klein export fuses projections (q, k and v in one
// layer): `fusedTargets` maps such a layer to the modules it holds, in both diffusers' and BFL's names.
//
// Text encoder layers, convolutions bigger than 1 × 1 and other adapter types (LoHa, LoKr) are skipped and counted.

import type { LinearNode, LowRankBranch } from '../onnx/external-weights';
import type { ImagePipeline } from '../../catalogue/image-models';

/** One adapter as the app passes it (RuntimeClient.load's `options.loras`). */
export interface LoraInput {
  name: string;
  /** The .safetensors file. */
  data: Blob | ArrayBuffer | Uint8Array;
  /** Multiplies the adapter's effect (1 by default). */
  strength?: number;
}

/** The load option that carries adapters. */
export const LORA_OPTION = 'loras';

/** What loading an adapter did. */
export interface LoraReport {
  name: string;
  /** Adapter layers applied to the model. */
  applied: number;
  /** Adapter layers in the file. */
  layers: number;
  /** Skipped: for the text encoder (not supported). */
  textEncoder: number;
  /** Skipped: no layer of this model has that name or shape (a few examples). */
  unmatched: string[];
  unmatchedCount: number;
}

interface Tensor {
  dtype: string;
  shape: number[];
  values(): Float32Array;
}

/** A safetensors file's tensors (float32, float16 and bfloat16), read when asked for. */
export function readSafetensors(bytes: Uint8Array): Map<string, Tensor> {
  if (bytes.byteLength < 8) throw new Error('Not a .safetensors file (too short).');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLength = Number(view.getBigUint64(0, true));
  if (headerLength <= 0 || 8 + headerLength > bytes.byteLength) throw new Error('Not a .safetensors file (bad header length).');
  let header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  try {
    header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)));
  } catch {
    throw new Error('Not a .safetensors file (unreadable header).');
  }
  const base = 8 + headerLength;
  const tensors = new Map<string, Tensor>();
  for (const [name, info] of Object.entries(header)) {
    if (name === '__metadata__') continue;
    const [start, end] = info.data_offsets;
    const raw = bytes.subarray(base + start, base + end);
    tensors.set(name, {
      dtype: info.dtype,
      shape: info.shape,
      values: () => toFloats(info.dtype, raw),
    });
  }
  return tensors;
}

function toFloats(dtype: string, raw: Uint8Array): Float32Array {
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  if (dtype === 'F32') {
    const out = new Float32Array(raw.byteLength / 4);
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
  }
  if (dtype === 'F16') {
    const out = new Float32Array(raw.byteLength / 2);
    for (let i = 0; i < out.length; i++) out[i] = halfToFloat(view.getUint16(i * 2, true));
    return out;
  }
  if (dtype === 'BF16') {
    const out = new Float32Array(raw.byteLength / 2);
    const word = new DataView(new ArrayBuffer(4));
    for (let i = 0; i < out.length; i++) {
      word.setUint32(0, view.getUint16(i * 2, true) << 16, true);
      out[i] = word.getFloat32(0, true);
    }
    return out;
  }
  throw new Error(`Unsupported tensor type in the adapter: ${dtype}.`);
}

function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exponent = (h >> 10) & 0x1f;
  const fraction = h & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

/** One adapter layer: down [rank, K], up [N, rank], and its scale (alpha / rank). */
export interface AdapterLayer {
  /** The module path as the file names it, normalised (see {@link moduleKey}). */
  key: string;
  /** As written in the file. */
  original: string;
  rank: number;
  k: number;
  n: number;
  scale: number;
  down(): Float32Array;
  up(): Float32Array;
}

const PAIRS: [string, string][] = [
  ['.lora_A.weight', '.lora_B.weight'],
  ['.lora_A.default.weight', '.lora_B.default.weight'],
  ['.lora_down.weight', '.lora_up.weight'],
  ['.lora.down.weight', '.lora.up.weight'],
];

const TEXT_ENCODER = /^(lora_te\d?_|te\d?[._]|text_encoders?(_\d)?\.|text_model\.|conditioner\.|cond_stage_model\.)/;

/** Prefixes a module path may carry in adapter files, before the denoiser's own path. */
const PREFIXES = [
  'base_model.model.',
  'model.diffusion_model.',
  'diffusion_model.',
  'transformer.',
  'unet.',
  'lora_unet_',
  'lora_transformer_',
];

/**
 * The module path, comparable across layouts: no prefix, lower case, dots and underscores alike. A UNet's
 * attention blocks in the original Stable Diffusion names (kohya's SD 1.x and SDXL files) become diffusers' names:
 * input_blocks.n.1 → down_blocks.(n − 1) / 3.attentions.(n − 1) % 3, output_blocks.n.1 → up_blocks.n / 3.attentions.n % 3,
 * middle_block.1 → mid_block.attentions.0 (diffusers' convert_ldm_unet_checkpoint; the same for SD 1.x and SDXL).
 */
export function moduleKey(path: string): string {
  let key = path;
  for (const prefix of PREFIXES) if (key.startsWith(prefix)) key = key.slice(prefix.length);
  key = key.toLowerCase().replace(/\./g, '_');
  return key
    .replace(/^input_blocks_(\d+)_1_/, (_, n: string) => `down_blocks_${Math.floor((+n - 1) / 3)}_attentions_${(+n - 1) % 3}_`)
    .replace(/^output_blocks_(\d+)_1_/, (_, n: string) => `up_blocks_${Math.floor(+n / 3)}_attentions_${+n % 3}_`)
    .replace(/^middle_block_1_/, 'mid_block_attentions_0_');
}

/** The adapter's layers, and how many were for the text encoder or of a kind that isn't supported. */
export function adapterLayers(tensors: Map<string, Tensor>): { layers: AdapterLayer[]; textEncoder: number; unsupported: string[] } {
  const layers: AdapterLayer[] = [];
  const unsupported: string[] = [];
  let textEncoder = 0;
  const seen = new Set<string>();
  for (const name of tensors.keys()) {
    const pair = PAIRS.find(([down]) => name.endsWith(down));
    if (!pair) {
      if (/\.(hada_|lokr_|diff$|diff_b$)/.test(name)) unsupported.push(name);
      continue;
    }
    const module = name.slice(0, -pair[0].length);
    if (seen.has(module)) continue;
    seen.add(module);
    if (TEXT_ENCODER.test(module)) {
      textEncoder++;
      continue;
    }
    const down = tensors.get(name)!;
    const up = tensors.get(module + pair[1]);
    if (!up) {
      unsupported.push(module);
      continue;
    }
    // Linear: down [rank, K], up [N, rank]; 1 × 1 convolutions add [.., 1, 1].
    const squeeze = (shape: number[]) => (shape.length === 4 && shape[2] === 1 && shape[3] === 1 ? shape.slice(0, 2) : shape);
    const ds = squeeze(down.shape);
    const us = squeeze(up.shape);
    if (ds.length !== 2 || us.length !== 2 || ds[0] !== us[1]) {
      unsupported.push(module);
      continue;
    }
    const rank = ds[0]!;
    const alphaTensor = tensors.get(`${module}.alpha`);
    const alpha = alphaTensor ? alphaTensor.values()[0]! : rank;
    layers.push({
      key: moduleKey(module),
      original: module,
      rank,
      k: ds[1]!,
      n: us[0]!,
      scale: alpha / rank,
      down: () => down.values(),
      up: () => up.values(),
    });
  }
  return { layers, textEncoder, unsupported };
}

/**
 * A graph layer and the modules it computes: one part for a plain layer, several side by side (equal widths) for a
 * fused one. Each part lists the names it goes by (any matches).
 */
export interface LayerTarget {
  node: string;
  parts: string[][];
  /** Names for the whole fused layer (BFL's fused qkv). */
  whole: string[];
}

/** The module path in a node's name: `/unet/down_blocks.0/…/to_q/MatMul` → `down_blocks.0.….to_q` (and without `unet.`). */
export function nodeModules(name: string): string[] {
  const path = name
    .replace(/^\//, '')
    .replace(/(\/(MatMul|Gemm|MatMulNBits)(_Q\d+|_quant)?|_Q\d+)$/, '')
    .replace(/\//g, '.');
  if (!path || /^(gemm|matmul)_?\d*$/i.test(path)) return [];
  const first = path.split('.')[0]!;
  const paths = ['unet', 'u', 'm', 'model', 'transformer'].includes(first) ? [path, path.slice(first.length + 1)] : [path];
  // Exports that name a Sequential's layer by its type, or leave out ModuleList's index (Z-Image's webnn export:
  // adaLN_modulation/Linear for adaLN_modulation.0, attention/to_out for attention.to_out.0).
  return paths.flatMap((p) => {
    const alias = p.replace(/\.Linear$/, '.0').replace(/\.to_out$/, '.to_out.0');
    return alias === p ? [p] : [p, alias];
  });
}

/**
 * The layers of FLUX.2 klein as our exporter (tools/export/export_flux2.py) names them, with diffusers' module names
 * for each part and BFL's for the fused whole.
 */
export function flux2Targets(name: string): LayerTarget | null {
  let m = /^\/double\.(\d+)\/(qkv|added_qkv|to_out|to_add_out|ff\/linear_in|ff\/linear_out|ff_context\/linear_in|ff_context\/linear_out)$/.exec(name);
  if (m) {
    const i = m[1];
    const p = `transformer_blocks.${i}`;
    const b = `double_blocks.${i}`;
    switch (m[2]) {
      case 'qkv':
        return { node: name, parts: [[`${p}.attn.to_q`], [`${p}.attn.to_k`], [`${p}.attn.to_v`]], whole: [`${b}.img_attn.qkv`] };
      case 'added_qkv':
        return {
          node: name,
          parts: [[`${p}.attn.add_q_proj`], [`${p}.attn.add_k_proj`], [`${p}.attn.add_v_proj`]],
          whole: [`${b}.txt_attn.qkv`],
        };
      case 'to_out':
        return { node: name, parts: [[`${p}.attn.to_out.0`, `${b}.img_attn.proj`]], whole: [] };
      case 'to_add_out':
        return { node: name, parts: [[`${p}.attn.to_add_out`, `${b}.txt_attn.proj`]], whole: [] };
      case 'ff/linear_in':
        return { node: name, parts: [[`${p}.ff.linear_in`, `${b}.img_mlp.0`]], whole: [] };
      case 'ff/linear_out':
        return { node: name, parts: [[`${p}.ff.linear_out`, `${b}.img_mlp.2`]], whole: [] };
      case 'ff_context/linear_in':
        return { node: name, parts: [[`${p}.ff_context.linear_in`, `${b}.txt_mlp.0`]], whole: [] };
      case 'ff_context/linear_out':
        return { node: name, parts: [[`${p}.ff_context.linear_out`, `${b}.txt_mlp.2`]], whole: [] };
    }
  }
  m = /^\/single\.(\d+)\/(to_qkv_mlp_proj|to_out)$/.exec(name);
  if (m) {
    const p = `single_transformer_blocks.${m[1]}`;
    const b = `single_blocks.${m[1]}`;
    return m[2] === 'to_qkv_mlp_proj'
      ? { node: name, parts: [[`${p}.attn.to_qkv_mlp_proj`, `${b}.linear1`]], whole: [] }
      : { node: name, parts: [[`${p}.attn.to_out`, `${b}.linear2`]], whole: [] };
  }
  const named: Record<string, string[]> = {
    '/context_embedder': ['context_embedder', 'txt_in'],
    '/mod_img/MatMul': ['double_stream_modulation_img.linear'],
    '/mod_txt/MatMul': ['double_stream_modulation_txt.linear'],
    '/mod_single/MatMul': ['single_stream_modulation.linear'],
    '/norm_out/linear': ['norm_out.linear'],
    '/x_embedder/MatMul': ['x_embedder', 'img_in'],
    '/proj_out/MatMul': ['proj_out', 'final_layer.linear'],
  };
  return named[name] ? { node: name, parts: [named[name]!], whole: [] } : null;
}

/** How a pipeline's denoiser layers are found: our FLUX.2 export's names, or the module paths in node names. */
export function targetsFor(kind: ImagePipeline['kind']): (name: string) => LayerTarget | null {
  if (kind === 'flux2') return flux2Targets;
  return (name) => {
    const modules = nodeModules(name);
    return modules.length ? { node: name, parts: [modules], whole: [] } : null;
  };
}

/** The graph role adapters apply to (the denoiser), or null if the pipeline has none that takes them. */
export function adapterRole(pipeline: ImagePipeline): 'unet' | 'transformer' | null {
  if ('unet' in pipeline) return 'unet';
  if (pipeline.kind === 'janus' || pipeline.kind === 'amused') return null;
  return 'transformer' in pipeline ? 'transformer' : null;
}

interface Contribution {
  layer: AdapterLayer;
  /** Output columns it adds to: [offset, offset + layer.n). */
  offset: number;
  strength: number;
}

/**
 * Matches the adapters' layers to the graph's and builds the branches (several adapters, or several parts of a fused
 * layer, on one layer stack their ranks). Reports per adapter what was applied.
 */
export function planBranches(
  graphLayers: LinearNode[],
  adapters: { name: string; strength: number; layers: AdapterLayer[]; textEncoder: number; unsupported: string[] }[],
  targets: (name: string) => LayerTarget | null,
): { branches: LowRankBranch[]; reports: LoraReport[] } {
  // Module key → (node, part index, part count) for every name a layer goes by.
  const index = new Map<string, { layer: LinearNode; part: number; parts: number }>();
  for (const layer of graphLayers) {
    const target = targets(layer.name);
    if (!target) continue;
    target.parts.forEach((names, part) => {
      for (const name of names) if (!index.has(moduleKey(name))) index.set(moduleKey(name), { layer, part, parts: target.parts.length });
    });
    for (const name of target.whole) if (!index.has(moduleKey(name))) index.set(moduleKey(name), { layer, part: 0, parts: 1 });
  }
  const byNode = new Map<string, { layer: LinearNode; contributions: Contribution[] }>();
  const reports: LoraReport[] = [];
  for (const adapter of adapters) {
    const unmatched: string[] = [...adapter.unsupported];
    let applied = 0;
    for (const layer of adapter.layers) {
      const hit = index.get(layer.key);
      const graphLayer = hit?.layer;
      const partWidth = graphLayer?.n != null && hit ? graphLayer.n / hit.parts : null;
      if (!hit || !graphLayer || (graphLayer.k != null && graphLayer.k !== layer.k) || (partWidth != null && partWidth !== layer.n)) {
        unmatched.push(layer.original);
        continue;
      }
      const entry = byNode.get(graphLayer.name) ?? { layer: graphLayer, contributions: [] };
      entry.contributions.push({ layer, offset: hit.part * layer.n, strength: adapter.strength });
      byNode.set(graphLayer.name, entry);
      applied++;
    }
    reports.push({
      name: adapter.name,
      applied,
      layers: adapter.layers.length + adapter.textEncoder + adapter.unsupported.length,
      textEncoder: adapter.textEncoder,
      unmatched: unmatched.slice(0, 5),
      unmatchedCount: unmatched.length,
    });
  }
  const branches: LowRankBranch[] = [];
  for (const { layer, contributions } of byNode.values()) {
    const k = contributions[0]!.layer.k;
    const n = layer.n ?? Math.max(...contributions.map((c) => c.offset + c.layer.n));
    const rank = contributions.reduce((sum, c) => sum + c.layer.rank, 0);
    const down = new Float32Array(k * rank);
    const up = new Float32Array(rank * n);
    let col = 0;
    for (const c of contributions) {
      const d = c.layer.down(); // [r, K]
      const u = c.layer.up(); // [n, r]
      const r = c.layer.rank;
      const scale = c.layer.scale * c.strength;
      for (let i = 0; i < r; i++) for (let j = 0; j < k; j++) down[j * rank + col + i] = d[i * k + j]!;
      for (let i = 0; i < r; i++) for (let j = 0; j < c.layer.n; j++) up[(col + i) * n + c.offset + j] = u[j * r + i]! * scale;
      col += r;
    }
    branches.push({ node: layer.name, rank, down, up });
  }
  return { branches, reports };
}
