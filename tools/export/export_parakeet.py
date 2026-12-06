"""Parakeet TDT (NVIDIA; parakeet-tdt-0.6b-v3, transformers' checkpoint) as three graphs for ONNX Runtime Web:

- encoder.onnx: input_features [1, T, 128] (NeMo log-mel, normalized per band: src/runtime/asr/features.ts) ->
  encoder_out [1, T', 640]: the FastConformer encoder (8x subsampling: 80 ms per frame) and its projection into the
  joint network's width.
- decoder.onnx: token [1, 1] (int64), h / c [2, 1, 640] (the LSTM's state) -> decoder_out [1, 640], h_out, c_out:
  the prediction network, run once per emitted token.
- joint.onnx: encoder_frame [1, 640], decoder_out [1, 640] -> logits [1, vocab + durations]: token logits (blank
  last) then duration logits (0..4 frames).

Greedy TDT decoding (src/runtime/asr/asr-engine.ts, and `transcribe` here, as transformers' generate): start with
the prediction network on the blank token from a zero state; at frame t, the joint's best token and duration; a
non-blank token is emitted and fed to the prediction network; t advances by the duration (at least 1 after a blank,
and after 10 tokens in a row without advancing).

    tools/export/.venv/bin/python tools/export/export_parakeet.py export SRC OUT
    tools/export/.venv/bin/python tools/export/export_parakeet.py check SRC OUT [CLIPS]
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def load(src: Path):
    from transformers import ParakeetForTDT
    return ParakeetForTDT.from_pretrained(str(src), torch_dtype=torch.float32).eval()


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_features):
        return self.model.get_audio_features(input_features=input_features).pooler_output


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.d = model.decoder

    def forward(self, token, h, c):
        out, (h2, c2) = self.d.lstm(self.d.embedding(token), (h, c))
        return self.d.decoder_projector(out)[:, -1], h2, c2


class Joint(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.j = model.joint

    def forward(self, encoder_frame, decoder_out):
        return self.j.head(self.j.activation(encoder_frame + decoder_out))


def export(src: Path, out: Path):
    model = load(src)
    cfg = model.config
    out.mkdir(parents=True, exist_ok=True)
    hd, layers = cfg.decoder_hidden_size, cfg.num_decoder_layers
    with torch.no_grad():
        torch.onnx.export(Encoder(model), (torch.zeros(1, 400, 128),), str(out / 'encoder.onnx'), input_names=['input_features'],
                          output_names=['encoder_out'], dynamic_axes={'input_features': {1: 'frames'}, 'encoder_out': {1: 'steps'}},
                          opset_version=17, dynamo=False)
        z = torch.zeros(layers, 1, hd)
        torch.onnx.export(Decoder(model), (torch.tensor([[cfg.blank_token_id]]), z, z), str(out / 'decoder.onnx'),
                          input_names=['token', 'h', 'c'], output_names=['decoder_out', 'h_out', 'c_out'], opset_version=17, dynamo=False)
        torch.onnx.export(Joint(model), (torch.zeros(1, hd), torch.zeros(1, hd)), str(out / 'joint.onnx'),
                          input_names=['encoder_frame', 'decoder_out'], output_names=['logits'], opset_version=17, dynamo=False)
    for f in ('config.json', 'generation_config.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    print('exported', out)


def transcribe(enc, dec, joint, feats: np.ndarray, cfg: dict) -> list[int]:
    blank, durations = cfg['blank_token_id'], cfg['durations']
    vocab = cfg['vocab_size']
    layers, hd = cfg['num_decoder_layers'], cfg['decoder_hidden_size']
    e = enc.run(None, {'input_features': feats})[0][0]
    h = np.zeros((layers, 1, hd), np.float32)
    c = np.zeros((layers, 1, hd), np.float32)
    d, h, c = dec.run(None, {'token': np.array([[blank]], np.int64), 'h': h, 'c': c})
    out: list[int] = []
    t, symbols = 0, 0
    while t < len(e):
        logits = joint.run(None, {'encoder_frame': e[t:t + 1], 'decoder_out': d})[0][0]
        token = int(np.argmax(logits[:vocab]))
        step = durations[int(np.argmax(logits[vocab:]))]
        if token == blank:
            step = max(step, 1)
            symbols = 0
        else:
            out.append(token)
            d, h, c = dec.run(None, {'token': np.array([[token]], np.int64), 'h': h, 'c': c})
            symbols += 1
            if step == 0 and symbols >= cfg.get('max_symbols_per_step', 10):
                step, symbols = 1, 0
            elif step > 0:
                symbols = 0
        t += step
    return out


def check(src: Path, out: Path, clips: int = 73):
    import onnxruntime as ort
    from transformers import AutoProcessor
    from asr_eval import librispeech, wer
    model = load(src)
    proc = AutoProcessor.from_pretrained(str(src))
    cfg = json.loads((src / 'config.json').read_text())
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    enc, dec, joint = (ort.InferenceSession(str(out / f'{g}.onnx'), opts, providers=['CPUExecutionProvider']) for g in ('encoder', 'decoder', 'joint'))
    refs, hf, ox = [], [], []
    for audio, text in librispeech(clips):
        inputs = proc(audio, sampling_rate=16000, return_tensors='pt')
        with torch.no_grad():
            g = model.generate(**inputs)
        seq = g.sequences if hasattr(g, 'sequences') else g
        hf.append(proc.batch_decode(seq, skip_special_tokens=True)[0])
        valid = int(inputs['attention_mask'][0].sum())
        feats = inputs['input_features'][:, :valid].numpy().astype(np.float32)
        ox.append(proc.batch_decode([transcribe(enc, dec, joint, feats, cfg)], skip_special_tokens=True)[0])
        refs.append(text)
    differ = sum(a.strip() != b.strip() for a, b in zip(hf, ox))
    print(f'clips {len(refs)}: transformers WER {wer(refs, hf):.4f}, onnx WER {wer(refs, ox):.4f}, transcripts differ {differ}')
    for a, b in list((a, b) for a, b in zip(hf, ox) if a.strip() != b.strip())[:3]:
        print('  hf:', a, '\n  ox:', b)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    cmd, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if cmd == 'export':
        export(src, out)
    elif cmd == 'check':
        check(src, out, int(sys.argv[4]) if len(sys.argv) > 4 else 73)
