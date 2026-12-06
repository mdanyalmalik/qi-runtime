// Microphone capture for speech recognition (page side: workers can't open the microphone): mono float32 audio at
// 16 kHz, in chunks of about 100 ms. Uses an AudioWorklet whose module is inline (a Blob URL), so there is no separate
// file for a bundler to place; where the browser won't run the audio graph at 16 kHz, it runs at the device's rate and
// the chunks are resampled.

import { ASR_SAMPLE_RATE, StreamResampler } from './features';

export interface Microphone {
  /** Stops capture and releases the microphone. */
  stop(): void;
  /** The device's own rate (the chunks are always 16 kHz). */
  readonly deviceRate: number;
}

export interface MicrophoneOptions {
  deviceId?: string;
  /** Called with each chunk's level (RMS, 0..1), for a meter. */
  onLevel?: (rms: number) => void;
}

const WORKLET = `
class Capture extends AudioWorkletProcessor {
  constructor() { super(); this.buffer = new Float32Array(Math.round(sampleRate / 10)); this.length = 0; }
  process(inputs) {
    const input = inputs[0] && inputs[0][0];
    if (input) {
      let i = 0;
      while (i < input.length) {
        const n = Math.min(input.length - i, this.buffer.length - this.length);
        this.buffer.set(input.subarray(i, i + n), this.length);
        this.length += n; i += n;
        if (this.length === this.buffer.length) { this.port.postMessage(this.buffer.slice()); this.length = 0; }
      }
    }
    return true;
  }
}
registerProcessor('qi-capture', Capture);
`;

export async function startMicrophone(onAudio: (chunk: Float32Array) => void, options: MicrophoneOptions = {}): Promise<Microphone> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      ...(options.deviceId && { deviceId: { exact: options.deviceId } }),
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  let context: AudioContext;
  let source: MediaStreamAudioSourceNode;
  try {
    context = new AudioContext({ sampleRate: ASR_SAMPLE_RATE });
    source = context.createMediaStreamSource(stream);
  } catch {
    // Some browsers can't connect a microphone to a context at another rate.
    context = new AudioContext();
    source = context.createMediaStreamSource(stream);
  }
  const url = URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' }));
  try {
    await context.audioWorklet.addModule(url);
  } finally {
    URL.revokeObjectURL(url);
  }
  const node = new AudioWorkletNode(context, 'qi-capture', { numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1 });
  const resampler = context.sampleRate === ASR_SAMPLE_RATE ? null : new StreamResampler(context.sampleRate, ASR_SAMPLE_RATE);
  node.port.onmessage = (event: MessageEvent<Float32Array>) => {
    const chunk = resampler ? resampler.push(event.data) : event.data;
    if (options.onLevel) {
      let sum = 0;
      for (const v of chunk) sum += v * v;
      options.onLevel(Math.sqrt(sum / Math.max(1, chunk.length)));
    }
    if (chunk.length) onAudio(chunk);
  };
  source.connect(node);
  if (context.state === 'suspended') await context.resume();
  let stopped = false;
  return {
    deviceRate: context.sampleRate,
    stop() {
      if (stopped) return;
      stopped = true;
      node.port.onmessage = null;
      source.disconnect();
      for (const track of stream.getTracks()) track.stop();
      void context.close();
    },
  };
}
