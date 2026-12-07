"""Fixtures for the speech-recognition front ends (src/runtime/asr/*.test.ts): 2 s of a LibriSpeech clip as int16, and
transformers' features for it (Whisper's log-mel at 80 and 128 bands, first 210 frames), plus tokenizer decodes.

    tools/export/.venv/bin/python tools/reference/make_asr_fixtures.py [cohere]

`cohere` writes only cohere-asr.json: CohereAsrFeatureExtractor's features for the same 2 s (dither off) and decodes
with Cohere Transcribe 2's tokenizer.
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'export'))
from asr_eval import librispeech  # noqa: E402

OUT = ROOT / 'src' / 'runtime' / 'asr' / '__fixtures__'
FRAMES = 210


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    from transformers import WhisperFeatureExtractor, WhisperTokenizerFast
    audio, text = next(librispeech(1))
    pcm = np.clip(np.round(audio[:32000] * 32767), -32768, 32767).astype(np.int16)
    x = pcm.astype(np.float32) / 32767
    fixture = {'text': text, 'audio_int16': b64(pcm), 'frames': FRAMES, 'features': {}}
    for mels in (80, 128):
        fe = WhisperFeatureExtractor(feature_size=mels)
        feats = fe(x, sampling_rate=16000, return_tensors='np').input_features[0].astype(np.float32)
        fixture['features'][str(mels)] = b64(feats[:, :FRAMES])
    tok = WhisperTokenizerFast.from_pretrained(str(ROOT / 'exports' / 'asr' / 'whisper-tiny'))
    samples = [' Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel.', ' Naïve café, 1,234 — «ok»?']
    fixture['decode'] = [{'ids': [50258, 50259, 50359, 50363, *tok.encode(s, add_special_tokens=False), 50257], 'text': s} for s in samples]
    (OUT / 'whisper-features.json').write_text(json.dumps(fixture))
    print('wrote', OUT / 'whisper-features.json')

    # Parakeet (NeMo) features for the same 2 s: transformers' extractor from the model's processor config.
    from transformers import ParakeetFeatureExtractor
    cfg = json.loads((ROOT / 'tools' / 'export' / '.cache' / 'hf' / 'parakeet-tdt-0.6b-v3' / 'processor_config.json').read_text())
    fe = ParakeetFeatureExtractor(**{k: v for k, v in cfg['feature_extractor'].items() if k != 'feature_extractor_type'})
    out = fe(x, sampling_rate=16000, return_tensors='np', return_attention_mask=True)
    valid = int(out['attention_mask'][0].sum())
    feats = out['input_features'][0][:valid].astype(np.float32)
    (OUT / 'parakeet-features.json').write_text(json.dumps({'frames': valid, 'features': b64(feats)}))
    print('wrote', OUT / 'parakeet-features.json', valid, 'frames')

    # Token decoding of the SentencePiece-style tokenizers (Moonshine, Parakeet) and Qwen3-ASR's prompt.
    from transformers import AutoTokenizer
    hf = ROOT / 'tools' / 'export' / '.cache' / 'hf'
    texts = ['Mister Quilter is the apostle of the middle classes.', "Nor is it — naïve, 1,234 «ok»? Ça va, Grüße!"]
    pieces = {}
    for name, d in (('moonshine', 'moonshine-streaming-tiny'), ('parakeet', 'parakeet-tdt-0.6b-v3')):
        tok = AutoTokenizer.from_pretrained(str(hf / d))
        pieces[name] = [{'ids': tok.encode(t, add_special_tokens=False), 'text': tok.decode(tok.encode(t, add_special_tokens=False), skip_special_tokens=True)} for t in texts]
    qtok = AutoTokenizer.from_pretrained(str(hf / 'qwen3-asr-0.6b-hf'))
    prompt = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>' + '<|audio_pad|>' * 3 + '<|audio_end|><|im_end|>\n<|im_start|>assistant\n'
    qwen = {'auto': qtok.encode(prompt, add_special_tokens=False), 'english': qtok.encode(prompt + 'language English<asr_text>', add_special_tokens=False),
            'output': qtok.encode('language English<asr_text>Hello there.', add_special_tokens=False)}
    (OUT / 'asr-tokenizers.json').write_text(json.dumps({'pieces': pieces, 'qwen': qwen}, ensure_ascii=False))
    print('wrote', OUT / 'asr-tokenizers.json')


def cohere():
    from transformers import CohereAsrFeatureExtractor, PreTrainedTokenizerFast
    src = ROOT / 'tools' / 'export' / '.cache' / 'hf' / 'cohere-transcribe-2.0-nano'
    audio, _ = next(librispeech(1))
    x = np.clip(np.round(audio[:32000] * 32767), -32768, 32767).astype(np.int16).astype(np.float32) / 32767
    cfg = json.loads((src / 'processor_config.json').read_text())['feature_extractor']
    fe = CohereAsrFeatureExtractor(**{k: v for k, v in cfg.items() if k != 'feature_extractor_type'} | {'dither': 0.0})
    out = fe(x, sampling_rate=16000, return_tensors='pt')
    valid = int(out['attention_mask'][0].sum())
    feats = out['input_features'][0][:valid].numpy().astype(np.float32)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(src / 'tokenizer.json'))
    texts = ['Mister Quilter is the apostle of the middle classes.', "Nor is it — naïve, 1,234 «ok»? Ça va, Grüße!",
             '很多人认为他们并非恐龙，因为他们有羽毛会飞。', 'ロスB数が小さいほど', 'Ως εκ τούτου 🙂']
    decode = [{'ids': tok.encode(t, add_special_tokens=False), 'text': tok.decode(tok.encode(t, add_special_tokens=False), skip_special_tokens=True).strip()}
              for t in texts]
    # Decoder prompts as the processor's chat template renders them, tokenized after the decoder start token (▁).
    import jinja2
    template = jinja2.Environment().from_string((src / 'chat_template.jinja').read_text())
    gen = json.loads((src / 'generation_config.json').read_text())
    prompts = []
    for language, mode in (('en', 'verbatim'), ('ja', 'clean'), (None, 'verbatim'), (None, 'clean')):
        messages = [{'role': 'user', 'content': [{'type': 'audio'}, {'type': 'text', 'language': language, 'transcript_mode': mode}]}]
        text = template.render(messages=messages, add_generation_prompt=True, raise_exception=lambda m: (_ for _ in ()).throw(ValueError(m)))
        prompts.append({'language': language or 'auto', 'mode': mode, 'ids': [gen['decoder_start_token_id'], *tok.encode(text, add_special_tokens=False)]})
    (OUT / 'cohere-asr.json').write_text(json.dumps({'frames': valid, 'features': b64(feats), 'decode': decode, 'prompts': prompts}, ensure_ascii=False))
    print('wrote', OUT / 'cohere-asr.json', valid, 'frames')


if __name__ == '__main__':
    cohere() if sys.argv[1:] == ['cohere'] else main()
