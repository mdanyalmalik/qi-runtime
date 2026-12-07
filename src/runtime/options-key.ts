import type { PipelineOptions } from './contract';

/**
 * Pipeline options as a string, to tell whether two loads asked for the same thing. Files (Blobs, as LoRA adapters
 * are passed) and byte arrays count by their size, type and name: JSON would make every Blob `{}`.
 */
export function optionsKey(options: PipelineOptions | undefined): string {
  return JSON.stringify(options ?? {}, (_key, value: unknown) => {
    if (typeof Blob !== 'undefined' && value instanceof Blob) {
      const file = value as Blob & { name?: string; lastModified?: number };
      return { blob: value.size, type: value.type, name: file.name, modified: file.lastModified };
    }
    if (value instanceof ArrayBuffer) return { bytes: value.byteLength };
    if (ArrayBuffer.isView(value)) return { bytes: value.byteLength };
    return value;
  });
}
