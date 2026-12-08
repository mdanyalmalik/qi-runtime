"""Stages our speech recognition exports for Hugging Face: exports/<repo>/ with the chosen graphs, the tokenizer and
configs, the licence, and a model card (what was changed, the files, how to decode, and the measured word error
rates). Then `pin_local.py exports/<repo>` prints the catalogue's file facts.

    tools/export/.venv/bin/python tools/export/asr_release.py MODEL      (a key of MODELS below)
"""

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXPORTS = ROOT / 'exports'
HF = HERE / '.cache' / 'hf'
LICENSES = HERE / 'licenses'
QI = '[Quick Inference](https://github.com/mdanyalmalik/quick-inf)'
RUNTIME = '[qi-runtime](https://github.com/mdanyalmalik/qi-runtime)'

APACHE = ('apache-2.0', 'Apache License 2.0')
MIT = ('mit', 'MIT License')
CC_BY = ('cc-by-4.0', 'Creative Commons Attribution 4.0')

WHISPER_FILES = ['encoder.onnx', 'decoder.onnx', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json', 'config.json',
                 'preprocessor_config.json']


def whisper(size: str, name: str, repo: str, variant: str, license: tuple, quant: str, wer: tuple, folder: str | None = None):
    return {'source': f'openai/whisper-{size}', 'name': name, 'repo': repo, 'dir': EXPORTS / 'asr' / (folder or f'whisper-{size}') / variant,
            'files': WHISPER_FILES, 'license': license, 'family': 'whisper', 'quant': quant, 'wer': wer, 'languages': ['multilingual']}


MOONSHINE_FILES = ['encoder.onnx', 'decoder.onnx', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json', 'config.json',
                   'preprocessor_config.json']


def moonshine(size: str, name: str, wer: tuple):
    return {'source': f'UsefulSensors/moonshine-streaming-{size}', 'name': name, 'repo': f'Moonshine-Streaming-{size.title()}-ONNX-WebGPU',
            'dir': EXPORTS / 'asr' / f'moonshine-{size}' / 'q8g4c8', 'files': MOONSHINE_FILES, 'license': MIT, 'family': 'moonshine',
            'quant': 'linear layers 8-bit, the token embedding lookup 4-bit, the encoder\'s convolutions 8-bit', 'wer': wer}


COHERE_FILES = ['encoder.onnx', 'decoder.onnx', 'cohere.json', 'tokenizer.json', 'tokenizer_config.json', 'config.json', 'generation_config.json',
                'processor_config.json', 'chat_template.jinja']


# wer: (transformers, ours) on the 73 LibriSpeech validation clips (asr_eval.py, Whisper's normalizer, greedy).
MODELS = {
    'whisper-tiny': whisper('tiny', 'Whisper Tiny', 'Whisper-Tiny-ONNX-WebGPU', 'q8g4', APACHE,
                            'linear layers 8-bit, the token embedding lookup 4-bit, the encoder\'s two input convolutions 4-bit', (0.1180, 0.1163)),
    'whisper-base': whisper('base', 'Whisper Base', 'Whisper-Base-ONNX-WebGPU', 'q8c8', APACHE,
                            'linear layers and the encoder\'s two input convolutions 8-bit; the token embedding lookup float32', (0.0821, 0.0821),
                            folder='whisper-base-var'),
    'whisper-small': whisper('small', 'Whisper Small', 'Whisper-Small-ONNX-WebGPU', 'q4', APACHE,
                             'linear layers and the token embedding lookup 4-bit, the encoder\'s two input convolutions 4-bit', (0.0616, 0.0590)),
    'whisper-medium': whisper('medium', 'Whisper Medium', 'Whisper-Medium-ONNX-WebGPU', 'q4c8', APACHE,
                              'linear layers and the token embedding lookup 4-bit, the encoder\'s two input convolutions 8-bit', (0.0470, 0.0470)),
    'whisper-large-v3': whisper('large-v3', 'Whisper Large v3', 'Whisper-Large-v3-ONNX-WebGPU', 'q4c8', APACHE,
                                'linear layers and the token embedding lookup 4-bit, the encoder\'s two input convolutions 8-bit', (0.0265, 0.0291)),
    'whisper-large-v3-turbo': whisper('large-v3-turbo', 'Whisper Large v3 Turbo', 'Whisper-Large-v3-Turbo-ONNX-WebGPU', 'q4c8', MIT,
                                      'linear layers and the token embedding lookup 4-bit, the encoder\'s two input convolutions 8-bit', (0.0325, 0.0325)),
    'moonshine-tiny': moonshine('tiny', 'Moonshine Streaming Tiny', (0.1052, 0.1086)),
    'moonshine-small': moonshine('small', 'Moonshine Streaming Small', (0.0582, 0.0607)),
    'moonshine-medium': moonshine('medium', 'Moonshine Streaming Medium', (0.0470, 0.0445)),
    'qwen3-asr-0.6b': {'source': 'Qwen/Qwen3-ASR-0.6B-hf', 'name': 'Qwen3-ASR 0.6B', 'repo': 'Qwen3-ASR-0.6B-ONNX-WebGPU',
                       'dir': EXPORTS / 'asr' / 'qwen3-asr-0.6b', 'license': APACHE, 'family': 'qwen3-asr', 'wer': (0.0376, 0.0419),
                       'quant': 'the language model 4-bit (k-quant)', 'files': None,
                       'measured': 'in Chrome with ONNX Runtime Web on WebGPU, the graphs as shipped'},
    'qwen3-asr-1.7b': {'source': 'Qwen/Qwen3-ASR-1.7B-hf', 'name': 'Qwen3-ASR 1.7B', 'repo': 'Qwen3-ASR-1.7B-ONNX-WebGPU',
                       'dir': EXPORTS / 'asr' / 'qwen3-asr-1.7b', 'license': APACHE, 'family': 'qwen3-asr', 'wer': (0.0317, 0.0334),
                       'quant': 'the language model 4-bit (round to nearest: k-quant needed more memory than our export machine had)',
                       'files': None, 'measured': 'in Chrome with ONNX Runtime Web on WebGPU, the graphs as shipped'},
    'cohere-transcribe-2-nano': {
        'source': 'CohereLabs/cohere-transcribe-2.0-nano', 'name': 'Cohere Transcribe 2 Nano', 'repo': 'Cohere-Transcribe-2-Nano-ONNX-WebGPU',
        'dir': EXPORTS / 'asr' / 'cohere-transcribe-2.0-nano' / 'q8g4', 'license': APACHE, 'family': 'cohere-asr', 'wer': (0.0274, 0.0282),
        'files': COHERE_FILES,
        'float_check': "In float32 its transcripts matched transformers' exactly on the 28 FLEURS clips in the original's tests/ "
                       "(each in its language and with the language detected).",
        'quant': "the encoder's linear layers and convolutions 8-bit; the decoder's linear layers and token embedding 4-bit. On the "
                 "original's 28 FLEURS clips (14 languages, each given and detected) the character error rate was 7.08% with "
                 "transformers and 7.16% with these files",
    },
    'cohere-transcribe-2': {
        'source': 'CohereLabs/cohere-transcribe-2.0', 'name': 'Cohere Transcribe 2', 'repo': 'Cohere-Transcribe-2-ONNX-WebGPU',
        'dir': EXPORTS / 'asr' / 'cohere-transcribe-2.0' / 'q4c8g4', 'license': APACHE, 'family': 'cohere-asr', 'wer': (0.0274, 0.0257),
        'files': ['encoder.onnx.data', *COHERE_FILES],
        'float_check': "In float32 (8 GB, too big to compare end to end with transformers here) the encoder's parts, run one "
                       "after another, matched PyTorch to within 0.03% of its largest output, and the decoder's logits to 1e-5; the "
                       "same export of the Nano size gave transformers' transcripts exactly.",
        'quant': "the encoder's linear layers 4-bit and its convolutions 8-bit (its weights in encoder.onnx.data); the decoder's "
                 "linear layers and token embedding 4-bit. On the original's 28 FLEURS clips (14 languages, each given and "
                 "detected) the character error rate was 6.53% with transformers and 6.73% with these files. The encoder was "
                 "exported in six parts (one process each, to bound memory), each quantized, then joined into one graph",
    },
    'parakeet-tdt-0.6b-v3': {
        'source': 'nvidia/parakeet-tdt-0.6b-v3', 'name': 'Parakeet TDT 0.6B v3', 'repo': 'Parakeet-TDT-0.6B-v3-ONNX-WebGPU',
        'dir': EXPORTS / 'asr' / 'parakeet-tdt-0.6b-v3' / 'q4c8', 'license': CC_BY, 'family': 'parakeet', 'wer': (0.0334, 0.0325),
        'files': ['encoder.onnx', 'decoder.onnx', 'joint.onnx', 'tokenizer.json', 'tokenizer_config.json', 'config.json', 'generation_config.json',
                  'processor_config.json'],
        'quant': 'the encoder\'s linear layers 4-bit and its convolutions 8-bit; the prediction and joint networks float32',
    },
}

CARD = """---
license: {license_id}
base_model:
- {source}
tags:
- onnx
- webgpu
- automatic-speech-recognition
- quick-inference
---

# {repo}

{intro}

## Changes from the original

{changes}

These are modified files: their outputs are close to, but not identical to, the original model's. On 73 LibriSpeech
validation clips (greedy decoding, Whisper's English text normalizer), the original (transformers, float32) had a word
error rate of {wer_hf:.1%} and these files {wer_ours:.1%} ({measured}).

## Files

{files}

## Decoding

{decoding}

Licence: the original's, the {license_name} ({source}); its text is in LICENSE. Exported with `tools/export/{exporter}` in {runtime}, the
runtime of {qi}.
"""

FAMILY = {
    'qwen3-asr': {
        'exporter': 'export_qwen3_asr.py',
        'intro': "Qwen's [{name}](https://huggingface.co/{source}) speech recognition model as ONNX graphs for running in a web browser "
                 "with ONNX Runtime Web's WebGPU backend, as used by Quick Inference: 16 kHz audio in, text out, in 30 languages it "
                 "can be told to use (and more it detects).",
        'changes': "- The audio encoder (1 s chunks through three convolutions, attention within 8 s windows, as transformers runs it) "
                   "with its projector, as one graph; linear layers and convolutions quantized to 8-bit.\n"
                   "- The token embedding lookup as its own graph, 4-bit (`GatherBlockQuantized`).\n"
                   "- The Qwen3 language model, built with ONNX Runtime GenAI's model builder from embeddings (`exclude_embeds`, "
                   "`-p int4 -e webgpu`, block size 32): {quant}; float16 activations and KV cache. Its attention node carries "
                   "Qwen3's per-head q/k norms, which ONNX Runtime runs on WebGPU and CUDA (not its CPU backend).",
        'files': "- `audio.onnx`: `input_features` float32 `[1, 128, F]` (Whisper's 128-band log-mel; F a multiple of 100), "
                 "`valid_frames` int64 `[1]` → `audio_embeds` float32 `[1, N, hidden]` (13 per full second).\n"
                 "- `embed.onnx`: `input_ids` int64 `[1, T]` → `embeds` float32 `[1, T, hidden]`.\n"
                 "- `lm/model.onnx`, `lm/model.onnx.data`, `lm/genai_config.json`: `inputs_embeds` float16 `[1, T, hidden]`, "
                 "`attention_mask` int64, `past_key_values.{{i}}.{{key,value}}` float16 → `logits` float16 `[1, T, 151936]`, `present.*`.\n"
                 "- `tokenizer.json`, `tokenizer_config.json`, `config.json`, `processor_config.json`, `chat_template.jinja`, "
                 "`generation_config.json`: the original's.",
        'decoding': "Prompt: `<|im_start|>system\\n<|im_end|>\\n<|im_start|>user\\n<|audio_start|>`, N `<|audio_pad|>` "
                    "(their embeddings replaced by `audio_embeds`), `<|audio_end|><|im_end|>\\n<|im_start|>assistant\\n`, then "
                    "`language English<asr_text>` to give the language (without it the model writes that line itself). Greedy "
                    "until `<|im_end|>` or `<|endoftext|>`; the text is what follows `<asr_text>`.",
    },
    'parakeet': {
        'exporter': 'export_parakeet.py',
        'intro': "NVIDIA's [{name}](https://huggingface.co/{source}) speech recognition model (FastConformer encoder, token-and-duration "
                 "transducer) as ONNX graphs for running in a web browser with ONNX Runtime Web's WebGPU backend, as used by Quick "
                 "Inference: 16 kHz audio in, text out, in 25 European languages.\n\nAttribution: Parakeet TDT 0.6B v3 by NVIDIA, "
                 "licensed under CC BY 4.0. These files are a modified version (converted and quantized, see below).",
        'changes': "- Three graphs from transformers' ParakeetForTDT: the encoder with its projection into the joint network's width, "
                   "the prediction network (embedding, 2-layer LSTM, projection) as one step with its state as inputs and outputs, and the "
                   "joint network. In float32 the transcripts match transformers' exactly.\n"
                   "- Quantized without calibration (round to nearest, symmetric, blocks of 32): {quant}.",
        'files': "- `encoder.onnx`: `input_features` float32 `[1, T, 128]` (NeMo log-mel, normalized per band, as "
                 "ParakeetFeatureExtractor; valid frames only) → `encoder_out` float32 `[1, T', 640]` (80 ms per step).\n"
                 "- `decoder.onnx`: `token` int64 `[1, 1]`, `h`, `c` float32 `[2, 1, 640]` → `decoder_out` `[1, 640]`, `h_out`, `c_out`.\n"
                 "- `joint.onnx`: `encoder_frame` `[1, 640]`, `decoder_out` `[1, 640]` → `logits` `[1, 8198]` (8193 token logits, the "
                 "last the blank, then 5 duration logits for 0–4 steps).\n"
                 "- `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json`, `processor_config.json`: the original's.",
        'decoding': "Greedy token-and-duration transducer decoding, as transformers' generate: the prediction network first runs on the "
                    "blank token (8192) from a zero state; at step t the joint gives the best token and duration; a non-blank token is "
                    "emitted and fed to the prediction network; t advances by the duration (at least 1 after a blank, and after 10 "
                    "tokens in a row at one step).",
    },
    'cohere-asr': {
        'exporter': 'export_cohere_asr.py',
        'intro': "Cohere's [{name}](https://huggingface.co/{source}) speech recognition model (FastConformer encoder, Transformer "
                 "decoder) as ONNX graphs for running in a web browser with ONNX Runtime Web's WebGPU backend, as used by Quick "
                 "Inference: 16 kHz audio in, text out, in 14 languages (given, or detected by the model), verbatim or clean.",
        'changes': "- Split into an encoder (with its projection to the decoder's width) that also computes every decoder layer's "
                   "cross-attention keys (after their RMSNorm) and values, once per window of up to 35 s, and a decoder step with a "
                   "key-value cache, written out in PyTorch from transformers' modules (cohere_asr_v2). {float_check}\n"
                   "- Quantized without calibration (round to nearest, symmetric, blocks of 32): {quant}.\n"
                   "- Not exported: the word timestamp heads.",
        'files': "- `encoder.onnx`: `input_features` float32 `[1, T, 128]` (NeMo log-mel, normalized per band, as "
                 "CohereAsrFeatureExtractor; valid frames only, at most 35 s) → `cross_key.{{i}}`, `cross_value.{{i}}` float32 "
                 "`[1, heads, T', 128]` (T' ≈ T / 8) for each decoder layer.\n"
                 "- `decoder.onnx`: `input_ids` int64 `[1, T]`, the cross keys and values, `past_key.{{i}}` / `past_value.{{i}}` "
                 "float32 `[1, kv_heads, P, 128]` → `logits` float32 `[1, T, 16384]`, `present_key.{{i}}`, `present_value.{{i}}`. "
                 "Rotary positions start at P.\n"
                 "- `cohere.json`: the prompt's token ids (per language and transcript mode), the end token and the length limit.\n"
                 "- `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json`, `processor_config.json`, "
                 "`chat_template.jinja`: the original's.",
        'decoding': "Greedy, as transformers' generate: the prompt `▁<|startofcontext|><|startoftranscript|><|pnc|>`, then "
                    "`<|verbatim|>` or `<|clean|>`, then `<|en|>` (any of the 14) or `<|unklang|>` to detect the language, in one "
                    "pass; then one token at a time until `<|endoftext|>` (512 positions at most). Longer audio is cut into "
                    "windows of up to 35 s at quiet points and the texts joined.",
    },
    'moonshine': {
        'exporter': 'export_moonshine.py',
        'intro': "Moonshine AI's [{name}](https://huggingface.co/{source}) English speech recognition model as ONNX graphs for running in "
                 "a web browser with ONNX Runtime Web's WebGPU backend, as used by Quick Inference: 16 kHz audio in, text out.",
        'changes': "- Split into an encoder (raw audio in 5 ms frames; its sliding-window attention as transformers applies it with an "
                   "attention mask) that also computes every decoder layer's cross-attention keys and values, and a decoder step with a "
                   "key-value cache, written out in PyTorch from transformers' modules. `asinh` is written as "
                   "`sign(x)·log(|x| + sqrt(x² + 1))` (PyTorch's ONNX exporter has none). In float32 its transcripts match transformers'.\n"
                   "- Quantized without calibration (round to nearest, symmetric, blocks of 32): {quant}. 4-bit linear layers lost too "
                   "much accuracy.",
        'files': "- `encoder.onnx`: `input_values` float32 `[1, S]` (S a multiple of 80) → `cross_key.{{i}}`, `cross_value.{{i}}` "
                 "float32 `[1, kv_heads, F, head_dim]` (F = S / 320) for each decoder layer.\n"
                 "- `decoder.onnx`: `input_ids` int64 `[1, T]`, the cross keys and values, `past_key.{{i}}` / `past_value.{{i}}` "
                 "→ `logits` float32 `[1, T, 32768]`, `present_key.{{i}}`, `present_value.{{i}}`. Rotary positions start at P.\n"
                 "- `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `config.json`, `preprocessor_config.json`: the original's.",
        'decoding': "Greedy from `<s>` (id 1) until `</s>` (id 2), at most 6.5 tokens per second of audio (plus 10). The audio is cut to "
                    "whole 5 ms frames.",
    },
    'whisper': {
        'exporter': 'export_whisper.py',
        'intro': "OpenAI's [{name}](https://huggingface.co/{source}) speech recognition model as ONNX graphs for running in a web browser "
                 "with ONNX Runtime Web's WebGPU backend, as used by Quick Inference: 16 kHz audio in, text out, in 99 languages.",
        'changes': "- Split into an encoder that also computes every decoder layer's cross-attention keys and values (once per 30 s of "
                   "audio), and a decoder step with a key-value cache, written out in PyTorch from transformers' modules "
                   "(no transformers cache classes in the graph). In float32 its transcripts match transformers' exactly.\n"
                   "- Quantized without calibration (round to nearest, symmetric, blocks of 32): {quant}.",
        'files': "- `encoder.onnx`: `input_features` float32 `[1, mels, 3000]` (log-mel of 30 s, as WhisperFeatureExtractor) → "
                 "`cross_key.{{i}}`, `cross_value.{{i}}` float32 `[1, heads, 1500, 64]` for each decoder layer.\n"
                 "- `decoder.onnx`: `input_ids` int64 `[1, T]`, the cross keys and values, `past_key.{{i}}` / `past_value.{{i}}` "
                 "float32 `[1, heads, P, 64]` → `logits` float32 `[1, T, vocab]`, `present_key.{{i}}`, `present_value.{{i}}` "
                 "`[1, heads, P + T, 64]`. Positions start at P.\n"
                 "- `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `config.json`, `preprocessor_config.json`: "
                 "the original's (the tokenizer as a fast tokenizer).",
        'decoding': "Greedy, as transformers' generate: `<|startoftranscript|>` (its logits give the language and the no-speech "
                    "probability), then `<|language|><|transcribe|><|notimestamps|>`, then one token at a time until `<|endoftext|>`, "
                    "with `suppress_tokens` (and `begin_suppress_tokens` at the first step) from generation_config.json.",
    },
}


QWEN_FILES = ['audio.onnx', 'embed.onnx', 'lm/model.onnx', 'lm/model.onnx.data', 'lm/genai_config.json', 'tokenizer.json',
              'tokenizer_config.json', 'config.json', 'processor_config.json', 'chat_template.jinja', 'generation_config.json']


def stage(key: str):
    m = MODELS[key]
    if m['files'] is None:
        m['files'] = QWEN_FILES
    fam = FAMILY[m['family']]
    out = EXPORTS / m['repo']
    out.mkdir(parents=True, exist_ok=True)
    for f in m['files']:
        (out / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(m['dir'] / f, out / f)
    fmt = {**m, 'license_id': m['license'][0], 'license_name': m['license'][1]}
    text = CARD.format(
        license_id=m['license'][0], license_name=m['license'][1], source=m['source'], repo=m['repo'], qi=QI, runtime=RUNTIME,
        exporter=fam['exporter'], wer_hf=m['wer'][0], wer_ours=m['wer'][1],
        measured=m.get('measured', 'ONNX Runtime, CPU; the same in Chrome with WebGPU'),
        intro=fam['intro'].format(**fmt), changes=fam['changes'].format(**fmt), files=fam['files'].format(**fmt),
        decoding=fam['decoding'].format(**fmt),
    )
    (out / 'README.md').write_text(text)
    # The original's licence text travels with the files (MIT asks for its notice; Apache 2.0 for a copy).
    licence = LICENSES / {'whisper': {'apache-2.0': 'apache-2.0.txt', 'mit': 'mit-openai-whisper.txt'},
                          'moonshine': {'mit': 'mit-moonshine.txt'}, 'qwen3-asr': {'apache-2.0': 'apache-2.0.txt'},
                          'parakeet': {'cc-by-4.0': 'cc-by-4.0-parakeet.txt'}, 'cohere-asr': {'apache-2.0': 'apache-2.0.txt'}}[m['family']][m['license'][0]]
    shutil.copy(licence, out / 'LICENSE')
    print('staged', out)


if __name__ == '__main__':
    stage(sys.argv[1])
