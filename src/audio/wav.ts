// WAV files: mono 16-bit PCM from float audio (saving generated speech), and float audio from a WAV file (audio to
// transcribe). Works in pages, workers and Node (no Web Audio needed).

/** Float samples in [-1, 1] (clipped outside it): one array, or pieces in order. */
export type AudioPieces = Float32Array | readonly Float32Array[];

/** A mono 16-bit PCM WAV file's bytes. */
export function encodeWavBytes(audio: AudioPieces, sampleRate: number): Uint8Array<ArrayBuffer> {
  const pieces = audio instanceof Float32Array ? [audio] : audio;
  const samples = pieces.reduce((n, p) => n + p.length, 0);
  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const text = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  text(0, 'RIFF');
  view.setUint32(4, 36 + samples * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true); // format chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // bytes per second
  view.setUint16(32, 2, true); // bytes per frame
  view.setUint16(34, 16, true); // bits per sample
  text(36, 'data');
  view.setUint32(40, samples * 2, true);
  let offset = 44;
  for (const piece of pieces) {
    for (let i = 0; i < piece.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, piece[i]!));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
  }
  return new Uint8Array(buffer);
}

/** A mono 16-bit PCM WAV file (an `audio/wav` Blob), e.g. to save or download generated speech. */
export function encodeWav(audio: AudioPieces, sampleRate: number): Blob {
  return new Blob([encodeWavBytes(audio, sampleRate)], { type: 'audio/wav' });
}

export interface DecodedWav {
  sampleRate: number;
  /** One array per channel, samples in [-1, 1]. */
  channels: Float32Array[];
}

/**
 * Float samples from a WAV file: PCM at 8, 16, 24 or 32 bits, or 32- or 64-bit float, any number of channels (also
 * WAVE_FORMAT_EXTENSIBLE). Chunks other than `fmt ` and `data` are skipped. Throws on anything else.
 */
export function decodeWav(bytes: ArrayBuffer | ArrayBufferView): DecodedWav {
  const view = ArrayBuffer.isView(bytes) ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength) : new DataView(bytes);
  const tag = (at: number) => String.fromCharCode(view.getUint8(at), view.getUint8(at + 1), view.getUint8(at + 2), view.getUint8(at + 3));
  if (view.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Not a WAV file (no RIFF/WAVE header).');
  let format: { code: number; channels: number; sampleRate: number; bits: number } | null = null;
  let data: { at: number; size: number } | null = null;
  for (let at = 12; at + 8 <= view.byteLength; ) {
    const id = tag(at);
    const size = view.getUint32(at + 4, true);
    const body = at + 8;
    if (id === 'fmt ') {
      let code = view.getUint16(body, true);
      // WAVE_FORMAT_EXTENSIBLE: the real format is the first two bytes of the sub-format GUID.
      if (code === 0xfffe && size >= 26) code = view.getUint16(body + 24, true);
      format = { code, channels: view.getUint16(body + 2, true), sampleRate: view.getUint32(body + 4, true), bits: view.getUint16(body + 14, true) };
    } else if (id === 'data') {
      data = { at: body, size: Math.min(size, view.byteLength - body) };
    }
    at = body + size + (size & 1); // chunks are padded to an even length
  }
  if (!format) throw new Error('WAV file has no format chunk.');
  if (!data) throw new Error('WAV file has no data chunk.');
  const { code, channels, sampleRate, bits } = format;
  const read = sampleReader(view, code, bits);
  if (!read || channels < 1) throw new Error(`Unsupported WAV format: code ${code}, ${bits} bits, ${channels} channels.`);
  const step = bits / 8;
  const frames = Math.floor(data.size / (step * channels));
  const out = Array.from({ length: channels }, () => new Float32Array(frames));
  for (let f = 0, at = data.at; f < frames; f++) {
    for (let c = 0; c < channels; c++, at += step) out[c]![f] = read(at);
  }
  return { sampleRate, channels: out };
}

function sampleReader(view: DataView, code: number, bits: number): ((at: number) => number) | null {
  if (code === 1) {
    if (bits === 8) return (at) => (view.getUint8(at) - 128) / 128;
    if (bits === 16) return (at) => view.getInt16(at, true) / 32768;
    if (bits === 24) return (at) => ((view.getUint8(at) | (view.getUint8(at + 1) << 8) | (view.getInt8(at + 2) << 16)) / 8388608);
    if (bits === 32) return (at) => view.getInt32(at, true) / 2147483648;
  }
  if (code === 3) {
    if (bits === 32) return (at) => view.getFloat32(at, true);
    if (bits === 64) return (at) => view.getFloat64(at, true);
  }
  return null;
}

/** The average of the channels (mono audio, e.g. for speech recognition). */
export function toMono(channels: readonly Float32Array[]): Float32Array {
  if (channels.length === 1) return channels[0]!;
  const out = new Float32Array(channels[0]?.length ?? 0);
  for (const ch of channels) for (let i = 0; i < out.length; i++) out[i]! += ch[i]! / channels.length;
  return out;
}
