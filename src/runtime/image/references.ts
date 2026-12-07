// Reference images for editing (FLUX.2 klein): each image is encoded by the VAE encoder into latent tokens that go
// after the image being made, as diffusers' Flux2KleinPipeline does (pipeline_flux2_klein.py): the i-th reference's
// tokens have positions (10 + 10·i, row, column, 0), the new image's (0, row, column, 0); the transformer's prediction
// for the reference tokens is dropped. Images are shrunk (keeping their shape) to their share of a budget, then
// centre-cropped to multiples of 16; pixels go in as [−1, 1]. The pipeline allows 1024² each; here all the references
// together get at most the output's area, so the transformer's sequence (and its attention's memory) at most doubles,
// and each at most MAX_REFERENCE_AREA, as the encoder's attention (one head over every 8 × 8 patch, not chunked)
// needs (area / 64)² × 4 bytes: 340 MB at 768².

export const MAX_REFERENCE_AREA = 768 * 768;

/** The most pixels each of `count` references is encoded at, for an output of `outputArea` pixels. */
export function referenceArea(outputArea: number, count: number): number {
  return Math.min(MAX_REFERENCE_AREA, Math.floor(outputArea / Math.max(1, count)));
}

/** Where the time axis of the i-th reference's positions sits. */
export function referenceTime(index: number): number {
  return 10 + 10 * index;
}

/** The size an image of width × height is encoded at: shrunk to `maxArea` if larger, then cut to multiples of 16. */
export function referenceSize(width: number, height: number, maxArea: number): { scaledWidth: number; scaledHeight: number; width: number; height: number } {
  let w = width;
  let h = height;
  if (w * h > maxArea) {
    const scale = Math.sqrt(maxArea / (w * h));
    w = Math.floor(w * scale);
    h = Math.floor(h * scale);
  }
  return { scaledWidth: w, scaledHeight: h, width: Math.floor(w / 16) * 16, height: Math.floor(h / 16) * 16 };
}

/** RGBA pixels → [1, 3, h, w] in [−1, 1]. */
export function pixelsToTensor(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) for (let c = 0; c < 3; c++) out[c * plane + i] = (rgba[i * 4 + c]! / 255) * 2 - 1;
  return out;
}

/** [1, 128, h, w] latents → [h·w, 128] tokens (row-major) and their positions [h·w, 4]. */
export function latentTokens(latents: Float32Array, channels: number, height: number, width: number, time: number): { tokens: Float32Array; ids: Float32Array } {
  const n = height * width;
  const tokens = new Float32Array(n * channels);
  const ids = new Float32Array(n * 4);
  for (let t = 0; t < n; t++) {
    for (let c = 0; c < channels; c++) tokens[t * channels + c] = latents[c * n + t]!;
    ids.set([time, Math.floor(t / width), t % width, 0], t * 4);
  }
  return { tokens, ids };
}

/** Decodes an image file and returns it at its encoding size (see {@link referenceSize}) as a [1, 3, h, w] tensor. */
export async function referencePixels(image: Blob, maxArea: number): Promise<{ data: Float32Array; width: number; height: number }> {
  const bitmap = await createImageBitmap(image);
  try {
    if (bitmap.width < 64 || bitmap.height < 64) throw new Error(`A reference image is too small (${bitmap.width} × ${bitmap.height}; at least 64 × 64).`);
    const size = referenceSize(bitmap.width, bitmap.height, maxArea);
    const canvas = new OffscreenCanvas(size.width, size.height);
    const context = canvas.getContext('2d')!;
    context.imageSmoothingQuality = 'high';
    // Scaled, then the centre cut to multiples of 16.
    const left = (size.scaledWidth - size.width) / 2;
    const top = (size.scaledHeight - size.height) / 2;
    context.drawImage(bitmap, -Math.floor(left), -Math.floor(top), size.scaledWidth, size.scaledHeight);
    const rgba = context.getImageData(0, 0, size.width, size.height).data;
    return { data: pixelsToTensor(rgba, size.width, size.height), width: size.width, height: size.height };
  } finally {
    bitmap.close();
  }
}
