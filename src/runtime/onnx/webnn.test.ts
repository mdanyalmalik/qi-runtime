import { describe, expect, it } from 'vitest';
import { acceleratorOption, chooseAccelerator, isWindows, recommendsWebnn } from './webnn';
import { convertFloat, dimsOfFeeds, StaticShapeSession, symbolicDims } from './static-session';
import type { InferenceSession } from 'onnxruntime-web/webgpu';

describe('choosing the accelerator', () => {
  const intelWindows = { webnn: true, gpuVendor: 'intel', windows: true };
  it('runs on WebGPU unless WebNN is chosen and available', () => {
    expect(chooseAccelerator('auto', intelWindows)).toBe('webgpu');
    expect(chooseAccelerator('webnn-gpu', intelWindows)).toBe('webnn-gpu');
    expect(chooseAccelerator('webnn-npu', { webnn: true })).toBe('webnn-npu');
    expect(chooseAccelerator('webnn-gpu', { webnn: false })).toBe('webgpu');
  });
  it('recommends WebNN for Intel GPUs on Windows (OpenVINO)', () => {
    expect(recommendsWebnn(intelWindows)).toBe(true);
    expect(recommendsWebnn({ ...intelWindows, windows: false })).toBe(false);
    expect(recommendsWebnn({ ...intelWindows, gpuVendor: 'nvidia' })).toBe(false);
    expect(recommendsWebnn({ ...intelWindows, webnn: false })).toBe(false);
  });
  it('reads the option', () => {
    expect(acceleratorOption({ accelerator: 'webnn-gpu' })).toBe('webnn-gpu');
    expect(acceleratorOption({ accelerator: 'openvino' })).toBe('auto');
    expect(acceleratorOption({})).toBe('auto');
    expect(isWindows('Mozilla/5.0 (Windows NT 10.0; Win64; x64)')).toBe(true);
  });
});

describe('sessions per input size (WebNN)', () => {
  const inputs = [
    { name: 'x', type: 10, dims: [1, 'image_seq', 128] as (number | string)[] },
    { name: 'ctx', type: 10, dims: [1, 'text_seq', 7680] as (number | string)[] },
  ];
  it('reads the sizes of symbolic dimensions from the feeds', () => {
    const names = symbolicDims(inputs, { text_seq: 512 });
    expect([...names]).toEqual(['image_seq']);
    expect(dimsOfFeeds(inputs, { x: { dims: [1, 1024, 128] }, ctx: { dims: [1, 512, 7680] } }, names)).toEqual({ image_seq: 1024 });
  });

  it('creates a session per size, keeping the most recent', async () => {
    const created: string[] = [];
    const released: string[] = [];
    const fake = (key: string) =>
      ({ run: async () => ({ key }), release: async () => void released.push(key) }) as unknown as InferenceSession;
    const session = new StaticShapeSession({ inputs, outputs: [{ name: 'pred', type: 1, dims: [] }] }, { text_seq: 512 }, async (dims) => {
      created.push(String(dims.image_seq));
      return fake(String(dims.image_seq));
    });
    expect(session.inputMetadata[0]).toMatchObject({ name: 'x', type: 'float16', shape: [1, 'image_seq', 128] });
    const feeds = (n: number) => ({ x: { dims: [1, n, 128] }, ctx: { dims: [1, 512, 7680] } }) as unknown as InferenceSession.FeedsType;
    await session.run(feeds(1024));
    await session.run(feeds(1024));
    await session.run(feeds(4096));
    expect(created).toEqual(['1024', '4096']);
    expect(released).toEqual(['1024']);
    await session.release();
    expect(released).toEqual(['1024', '4096']);
  });
});

describe('a graph WebNN can’t compile', () => {
  it('runs on the fallback (WebGPU) from then on', async () => {
    const inputs = [{ name: 'x', type: 1, dims: [1, 'n'] as (number | string)[] }];
    let attempts = 0;
    let fallbacks = 0;
    const session = new StaticShapeSession(
      { inputs, outputs: [{ name: 'y', type: 1, dims: [] }] },
      {},
      async () => {
        attempts++;
        throw new Error('Integer overflow');
      },
      1,
      null,
      'textEncoder',
      async () => {
        fallbacks++;
        return { run: async () => ({ y: 'from fallback' }), release: async () => {} } as unknown as InferenceSession;
      },
    );
    const feeds = { x: { dims: [1, 4] } } as unknown as InferenceSession.FeedsType;
    expect(await session.run(feeds)).toEqual({ y: 'from fallback' });
    expect(await session.run(feeds)).toEqual({ y: 'from fallback' });
    expect([attempts, fallbacks, session.onFallback]).toEqual([1, 1, true]);
  });
});

describe('float types at the boundary (WebNN computes in float32)', () => {
  const make = (type: 'float16' | 'float32', data: Uint16Array | Float32Array, dims: readonly number[]) =>
    ({ type, data, dims, dispose() {} }) as unknown as import('onnxruntime-web/webgpu').Tensor;
  it('converts float16 bits to float32 and back', () => {
    const half = make('float16', Uint16Array.from([0x3c00, 0xc000, 0x3555, 0x0000]), [4]); // 1, −2, ≈0.333, 0
    const single = convertFloat(half, 'float32', make);
    expect(Array.from(single.data as Float32Array).map((v) => +v.toFixed(3))).toEqual([1, -2, 0.333, 0]);
    expect(Array.from(convertFloat(single, 'float16', make).data as Uint16Array)).toEqual([0x3c00, 0xc000, 0x3555, 0x0000]);
    const ids = make('float32', Float32Array.from([1]), [1]);
    expect(convertFloat(ids, 'float32', make)).toBe(ids);
  });
});
