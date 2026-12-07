import { existsSync, readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import { describeUnless } from '../../test-support/describe-unless';
import { latentTokens, MAX_REFERENCE_AREA, pixelsToTensor, referenceArea, referenceSize, referenceTime } from './references';

describe('reference images (FLUX.2 editing)', () => {
  it('places the i-th reference at time 10 + 10·i (diffusers _prepare_image_ids, scale 10)', () => {
    expect([0, 1, 2].map(referenceTime)).toEqual([10, 20, 30]);
  });

  it('shrinks to the area limit keeping the shape, then cuts to multiples of 16', () => {
    expect(referenceSize(1000, 700, 1024 * 1024)).toEqual({ scaledWidth: 1000, scaledHeight: 700, width: 992, height: 688 });
    const big = referenceSize(2048, 1024, 512 * 512);
    expect(big.scaledWidth * big.scaledHeight).toBeLessThanOrEqual(512 * 512);
    expect(big.width % 16 + (big.height % 16)).toBe(0);
    expect(big.scaledWidth / big.scaledHeight).toBeCloseTo(2, 1);
  });

  it('shares the output’s area among the references, each at most 768²', () => {
    expect(referenceArea(512 * 512, 1)).toBe(512 * 512);
    expect(referenceArea(512 * 512, 4)).toBe(256 * 256);
    expect(referenceArea(1024 * 1024, 1)).toBe(MAX_REFERENCE_AREA);
  });

  it('packs latents into row-major tokens with their positions', () => {
    // [1, 2 channels, 2 rows, 3 columns]
    const latents = Float32Array.from([0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]);
    const { tokens, ids } = latentTokens(latents, 2, 2, 3, 20);
    expect(Array.from(tokens)).toEqual([0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15]);
    expect(Array.from(ids.subarray(16, 20))).toEqual([20, 1, 1, 0]);
  });

  it('scales pixels to [−1, 1], channels first', () => {
    const t = pixelsToTensor(Uint8ClampedArray.from([255, 0, 51, 255, 0, 255, 0, 255]), 2, 1);
    expect(Array.from(t).map((v) => +v.toFixed(2))).toEqual([1, -1, -1, 1, -0.6, -1]);
  });
});

/** A float32 .npy file's values. */
function npy(path: URL): Float32Array {
  const bytes = readFileSync(path);
  const headerLength = bytes.readUInt16LE(8);
  const data = bytes.subarray(10 + headerLength);
  return new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
}

const ENCODER = new URL(
  '../../../tools/reference/.cache/danyalmalik__FLUX.2-klein-4B-ONNX-WebGPU/0000000000000000000000000000000000000000/vae_encoder.onnx',
  import.meta.url,
);

describeUnless(!existsSync(ENCODER))('FLUX.2 VAE encoder export (ONNX Runtime Web, CPU)', () => {
  it('matches diffusers’ _encode_vae_image', async () => {
    const fixtures = new URL('./__fixtures__/flux2-vae-encoder/', import.meta.url);
    const image = npy(new URL('image.npy', fixtures));
    const expected = npy(new URL('latents.npy', fixtures));
    const session = await ort.InferenceSession.create(new Uint8Array(readFileSync(ENCODER)), { executionProviders: ['wasm'] });
    const out = await session.run({ image: new ort.Tensor('float32', image, [1, 3, 64, 64]) });
    await session.release();
    const latents = out.latents!.data as Float32Array;
    expect(out.latents!.dims).toEqual([1, 128, 4, 4]);
    let max = 0;
    latents.forEach((v, i) => (max = Math.max(max, Math.abs(v - expected[i]!))));
    expect(max).toBeLessThan(1e-3);
  }, 60_000);
});
