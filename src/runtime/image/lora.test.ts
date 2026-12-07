import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import { addLowRankBranches, type LinearNode } from '../onnx/external-weights';
import { adapterLayers, flux2Targets, moduleKey, nodeModules, planBranches, readSafetensors, targetsFor } from './lora';

/** A .safetensors file of float32 tensors. */
function safetensors(tensors: Record<string, { shape: number[]; values: number[] }>): Uint8Array {
  let offset = 0;
  const header: Record<string, unknown> = {};
  for (const [name, t] of Object.entries(tensors)) {
    header[name] = { dtype: 'F32', shape: t.shape, data_offsets: [offset, offset + t.values.length * 4] };
    offset += t.values.length * 4;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let at = 8 + json.length;
  for (const t of Object.values(tensors)) {
    out.set(new Uint8Array(Float32Array.from(t.values).buffer), at);
    at += t.values.length * 4;
  }
  return out;
}

const seq = (n: number, scale = 0.1) => Array.from({ length: n }, (_, i) => ((i % 7) - 3) * scale);

describe('adapter names', () => {
  it('compares module paths across layouts', () => {
    expect(moduleKey('transformer.transformer_blocks.0.attn.to_q')).toBe(moduleKey('lora_transformer_transformer_blocks_0_attn_to_q'));
    expect(moduleKey('lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q')).toBe(
      moduleKey('unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q'),
    );
    expect(moduleKey('diffusion_model.double_blocks.3.img_attn.qkv')).toBe('double_blocks_3_img_attn_qkv');
  });

  it('reads kohya’s original Stable Diffusion UNet names as diffusers’', () => {
    // SDXL: input_blocks.4.1 is down_blocks.1.attentions.0; output_blocks.5.1 is up_blocks.1.attentions.2.
    expect(moduleKey('lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q')).toBe('down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q');
    expect(moduleKey('lora_unet_output_blocks_5_1_proj_in')).toBe('up_blocks_1_attentions_2_proj_in');
    expect(moduleKey('lora_unet_middle_block_1_transformer_blocks_9_ff_net_2')).toBe('mid_block_attentions_0_transformer_blocks_9_ff_net_2');
    // SD 1.x: input_blocks.2.1 is down_blocks.0.attentions.1; output_blocks.11.1 is up_blocks.3.attentions.2.
    expect(moduleKey('lora_unet_input_blocks_2_1_proj_out')).toBe('down_blocks_0_attentions_1_proj_out');
    expect(moduleKey('lora_unet_output_blocks_11_1_proj_out')).toBe('up_blocks_3_attentions_2_proj_out');
  });

  it('reads module paths from node names', () => {
    expect(nodeModules('/unet/down_blocks.0/attentions.0/transformer_blocks.0/attn1/to_q/MatMul')).toEqual([
      'unet.down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q',
      'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q',
    ]);
    expect(nodeModules('/model/layers.13/attention/to_q_Q4')).toContain('layers.13.attention.to_q');
    expect(nodeModules('/down_blocks.1/attentions.0/transformer_blocks.0/attn1/to_q/MatMul_quant')).toEqual([
      'down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q',
    ]);
    expect(nodeModules('gemm_170')).toEqual([]);
    expect(nodeModules('/model/layers.0/attention/to_out_Q4')).toContain('layers.0.attention.to_out.0');
    expect(nodeModules('/model/layers.0/adaLN_modulation/Linear')).toContain('layers.0.adaLN_modulation.0');
  });

  it('maps our FLUX.2 export’s fused layers to diffusers’ and BFL’s names', () => {
    expect(flux2Targets('/double.2/qkv')).toEqual({
      node: '/double.2/qkv',
      parts: [['transformer_blocks.2.attn.to_q'], ['transformer_blocks.2.attn.to_k'], ['transformer_blocks.2.attn.to_v']],
      whole: ['double_blocks.2.img_attn.qkv'],
    });
    expect(flux2Targets('/single.7/to_out')?.parts).toEqual([['single_transformer_blocks.7.attn.to_out', 'single_blocks.7.linear2']]);
    expect(flux2Targets('/double.0/attn/Split')).toBeNull();
  });
});

describe('adapter files', () => {
  it('reads PEFT and kohya layers, skipping the text encoder', () => {
    const file = safetensors({
      'transformer.blocks.0.attn.to_q.lora_A.weight': { shape: [2, 4], values: seq(8) },
      'transformer.blocks.0.attn.to_q.lora_B.weight': { shape: [3, 2], values: seq(6) },
      'lora_unet_blocks_1_ff.lora_down.weight': { shape: [1, 4, 1, 1], values: seq(4) },
      'lora_unet_blocks_1_ff.lora_up.weight': { shape: [3, 1, 1, 1], values: seq(3) },
      'lora_unet_blocks_1_ff.alpha': { shape: [], values: [0.5] },
      'lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight': { shape: [1, 4], values: seq(4) },
      'lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight': { shape: [3, 1], values: seq(3) },
    });
    const { layers, textEncoder } = adapterLayers(readSafetensors(file));
    expect(textEncoder).toBe(1);
    expect(layers.map((l) => [l.key, l.rank, l.k, l.n, l.scale])).toEqual([
      ['blocks_0_attn_to_q', 2, 4, 3, 1],
      ['blocks_1_ff', 1, 4, 3, 0.5],
    ]);
  });

  it('rejects files that aren’t safetensors', () => {
    expect(() => readSafetensors(new Uint8Array(4))).toThrow(/safetensors/);
  });
});

describe('planning branches', () => {
  const layer = (name: string, k: number, n: number): LinearNode => ({ name, opType: 'MatMul', input: 'x', output: 'y', float16: false, k, n });

  it('stacks the parts of a fused layer into one block-diagonal update', () => {
    const file = safetensors({
      'transformer.transformer_blocks.0.attn.to_k.lora_A.weight': { shape: [1, 2], values: [1, 2] },
      'transformer.transformer_blocks.0.attn.to_k.lora_B.weight': { shape: [2, 1], values: [3, 4] },
    });
    const adapter = { name: 'a', strength: 2, ...adapterLayers(readSafetensors(file)) };
    const { branches, reports } = planBranches([layer('/double.0/qkv', 2, 6)], [adapter], flux2Targets);
    expect(reports[0]).toMatchObject({ applied: 1, unmatchedCount: 0 });
    const [b] = branches;
    expect(b!.rank).toBe(1);
    expect(Array.from(b!.down)).toEqual([1, 2]); // [K=2, r=1]
    // [r=1, N=6]: only k's columns (2–3), scaled by the strength.
    expect(Array.from(b!.up)).toEqual([0, 0, 6, 8, 0, 0]);
  });

  it('reports layers that match nothing or have the wrong shape', () => {
    const file = safetensors({
      'unet.blocks.0.attn.to_q.lora_A.weight': { shape: [1, 5], values: seq(5) },
      'unet.blocks.0.attn.to_q.lora_B.weight': { shape: [3, 1], values: seq(3) },
      'unet.nowhere.lora_A.weight': { shape: [1, 4], values: seq(4) },
      'unet.nowhere.lora_B.weight': { shape: [3, 1], values: seq(3) },
    });
    const adapter = { name: 'a', strength: 1, ...adapterLayers(readSafetensors(file)) };
    const { branches, reports } = planBranches([layer('/blocks.0/attn/to_q/MatMul', 4, 3)], [adapter], targetsFor('sd'));
    expect(branches).toEqual([]);
    expect(reports[0]).toMatchObject({ applied: 0, unmatchedCount: 2 });
  });
});

describe('LoRA branches in a graph (ONNX Runtime Web, CPU)', () => {
  const model = new Uint8Array(readFileSync(new URL('../onnx/__fixtures__/lora-branches.onnx', import.meta.url)));
  const x = Float32Array.from({ length: 64 }, (_, i) => Math.sin(i));
  const run = async (bytes: Uint8Array) => {
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
    const out = await session.run({ x: new ort.Tensor('float32', x, [2, 32]) });
    await session.release();
    return Object.fromEntries(['a', 'b', 'c'].map((n) => [n, out[n]!.data as Float32Array]));
  };

  it('adds x · down · up to MatMul, Gemm (transB) and MatMulNBits layers', async () => {
    const rank = 2;
    const down = Float32Array.from({ length: 32 * rank }, (_, i) => Math.cos(i) * 0.1);
    const up = Float32Array.from({ length: rank * 8 }, (_, i) => ((i % 5) - 2) * 0.25);
    let offered: LinearNode[] = [];
    const edited = addLowRankBranches(model, (layers) => {
      offered = layers;
      return layers.map((l) => ({ node: l.name, rank, down, up }));
    });
    expect(offered.map((l) => [l.name, l.opType, l.k, l.n, l.float16])).toEqual([
      ['/blocks.0/attn/to_q/MatMul', 'MatMul', 32, 8, false],
      ['/blocks.0/ff/net.2/Gemm', 'Gemm', 32, 8, false],
      ['/blocks.1/attn/to_k', 'MatMulNBits', 32, 8, true],
    ]);
    const before = await run(model);
    const after = await run(edited!);
    const delta = new Float32Array(16);
    for (let row = 0; row < 2; row++)
      for (let j = 0; j < 8; j++) {
        let sum = 0;
        for (let r = 0; r < rank; r++) {
          let low = 0;
          for (let k = 0; k < 32; k++) low += x[row * 32 + k]! * down[k * rank + r]!;
          sum += low * up[r * 8 + j]!;
        }
        delta[row * 8 + j] = sum;
      }
    for (const name of ['a', 'b'] as const)
      after[name]!.forEach((v, i) => expect(v - before[name]![i]!).toBeCloseTo(delta[i]!, 4));
    // float16 branch: looser.
    after.c!.forEach((v, i) => expect(Math.abs(v - before.c![i]! - delta[i]!)).toBeLessThan(0.02 + Math.abs(delta[i]!) * 0.01));
  });

  it('leaves the graph alone without branches', () => {
    expect(addLowRankBranches(model, () => [])).toBeNull();
  });
});
