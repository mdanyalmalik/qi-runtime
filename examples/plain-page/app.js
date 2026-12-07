// The runtime from copied assets (./qi-runtime/index.js), no bundler. One model is loaded at a time: loading another
// unloads the last.
import { RuntimeClient, decodeWav, toMono, resample, encodeWav, startMicrophone, findSpeechModel, ASR_SAMPLE_RATE } from './qi-runtime/index.js';

const client = new RuntimeClient();
const $ = (id) => document.getElementById(id);

client.subscribe(() => {
  const s = client.getStatus();
  const p = s.progress;
  const bytes = p?.phase === 'downloading' ? ` ${Math.round((100 * p.loadedBytes) / p.totalBytes)}%` : '';
  $('status').textContent = s.error ? `${s.state}: ${s.error.message}` : `${s.state}${s.modelId ? ` (${s.modelId})` : ''}${bytes}`;
});

async function transcribe(audio) {
  await client.load('whisper-tiny');
  const { result } = client.transcribe({ audio, language: 'en' }, (text) => ($('transcript').textContent = text));
  $('transcript').textContent = (await result).text;
}

$('wav').onchange = async () => {
  const wav = decodeWav(await $('wav').files[0].arrayBuffer());
  await transcribe(resample(toMono(wav.channels), wav.sampleRate));
};

$('mic').onclick = async () => {
  const chunks = [];
  const mic = await startMicrophone((chunk) => chunks.push(chunk)); // 16 kHz mono chunks
  await new Promise((r) => setTimeout(r, 5000));
  mic.stop();
  const audio = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  chunks.reduce((at, c) => (audio.set(c, at), at + c.length), 0);
  await transcribe(audio);
};

$('speak').onclick = async () => {
  await client.load('kitten-tts-nano-0.8');
  const model = client.getStatus().modelId;
  const pieces = [];
  const ctx = new AudioContext();
  const { result } = client.generateSpeech({ text: $('say').value, settings: findSpeechModel(model).defaults }, (p) => pieces.push(p.audio));
  const { sampleRate } = await result;
  const all = new Float32Array(pieces.reduce((n, p) => n + p.length, 0));
  pieces.reduce((at, p) => (all.set(p, at), at + p.length), 0);
  const buffer = ctx.createBuffer(1, all.length, sampleRate);
  buffer.copyToChannel(all, 0);
  const src = ctx.createBufferSource();
  src.buffer = buffer;
  src.connect(ctx.destination);
  src.start();
  $('download').href = URL.createObjectURL(encodeWav(all, sampleRate));
  $('download').hidden = false;
  console.log(`spoke with ${model} at ${sampleRate} Hz (speech recognition expects ${ASR_SAMPLE_RATE} Hz)`);
};

let reply = null;
$('ask').onclick = async () => {
  await client.load('smollm2-360m-instruct');
  $('reply').textContent = '';
  // options override the model's defaults (findModel(id).generation); leave them out to use those.
  reply = client.generate({ turns: [{ role: 'user', content: $('prompt').value }], options: { maxNewTokens: 200 } }, (text) => ($('reply').textContent += text));
  try {
    const { finishReason } = await reply.result; // 'stop', 'length', or 'cancelled' after Stop (the text so far stays)
    console.log('reply finished:', finishReason);
  } catch (err) {
    $('reply').textContent += `\n[${err.code}] ${err.message}`;
  }
};
$('stop').onclick = () => reply?.cancel();
