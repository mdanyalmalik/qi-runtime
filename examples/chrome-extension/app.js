// Runs in the extension's own page (chrome-extension://<id>/app.html). The runtime's files are copied into the
// extension (qi-runtime/, see README.md) and found relative to index.js; models download from Hugging Face once and
// are saved in the extension's storage, apart from any website's.
import { RuntimeClient, decodeWav, toMono, resample } from './qi-runtime/index.js';

const client = new RuntimeClient({ database: 'transcriber', modelsFolder: 'transcriber-models' });
const $ = (id) => document.getElementById(id);
client.subscribe(() => {
  const s = client.getStatus();
  $('status').textContent = s.error ? `${s.state}: ${s.error.message}` : `${s.state}${s.modelId ? ` (${s.modelId})` : ''}`;
});

/** Transcribes WAV bytes (also called by tests through the DevTools protocol). */
async function transcribeWav(bytes) {
  await client.load('whisper-tiny');
  const wav = decodeWav(bytes);
  const { result } = client.transcribe({ audio: resample(toMono(wav.channels), wav.sampleRate), language: 'en' });
  return (await result).text;
}

$('wav').onchange = async () => {
  $('transcript').textContent = await transcribeWav(await $('wav').files[0].arrayBuffer());
};

Object.assign(globalThis, { transcriber: { client, transcribeWav } });
