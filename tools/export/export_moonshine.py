"""Moonshine Streaming (Moonshine AI / Useful Sensors; tiny, small, medium) as two graphs for ONNX Runtime Web:

- encoder.onnx: input_values [1, S] (16 kHz audio, S a multiple of 80: 5 ms frames) -> cross_key.{i},
  cross_value.{i} [1, kv_heads, F, head_dim] for each decoder layer, F = frames after the two stride-2 convolutions
  (20 ms each). The encoder's layers attend within their sliding windows (16 frames back, 0 or 3 ahead, as
  transformers applies them when given an attention mask); its output gets the decoder's learned positions and
  projection, then each decoder layer's cross-attention key and value projections.
- decoder.onnx: input_ids [1, T], the cross keys and values, past_key.{i} / past_value.{i} [1, kv_heads, P,
  head_dim] -> logits [1, T, vocab] and present_key.{i} / present_value.{i}. Rotary positions (partial, interleaved)
  start at P.

Decoding is greedy from <s> (id 1) to </s> (id 2). The audio is cut to whole 5 ms frames (transformers zeroes a
partial last frame; cutting it is the same up to that frame).

    tools/export/.venv/bin/python tools/export/export_moonshine.py export SRC OUT
    tools/export/.venv/bin/python tools/export/export_moonshine.py check SRC OUT [CLIPS]
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
FRAME = 80


def band_mask(n: int, left: int, right: int) -> torch.Tensor:
    q = torch.arange(n)[:, None]
    k = torch.arange(n)[None, :]
    d = q - k
    allowed = ((d >= 0) & (d < left)) | ((d < 0) & (-d < right))
    return torch.where(allowed, 0.0, -1e9)[None, None]


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.decoder = model.model.decoder

    def forward(self, input_values):
        enc = self.encoder
        h, _ = enc.embedder(input_values)
        n = h.shape[1]
        for i, layer in enumerate(enc.layers):
            left, right = enc.config.sliding_windows[i]
            h = layer(h, attention_mask=band_mask(n, left, right))
        h = enc.final_norm(h)
        d = self.decoder
        h = d.proj(h + d.pos_emb.weight[:n][None])
        out = []
        for layer in d.layers:
            a = layer.encoder_attn
            k = a.k_proj(h).view(1, n, a.config.num_key_value_heads, a.head_dim).transpose(1, 2)
            v = a.v_proj(h).view(1, n, a.config.num_key_value_heads, a.head_dim).transpose(1, 2)
            out += [k, v]
        return tuple(out)


def rotate_half(x):
    # Pairs (x0, x1) -> (-x1, x0), as transformers' interleaved rotate_half, with reshapes the exporter handles.
    h, d = x.shape[1], x.shape[-1]
    pairs = x.reshape(1, h, -1, d // 2, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(1, h, -1, d)


def interleave(c):
    # c[..., :half] with each value repeated twice (transformers' repeat_interleave(2, dim=-1)).
    half = c.shape[-1] // 2
    c = c[..., :half]
    return torch.stack((c, c), dim=-1).reshape(1, 1, -1, 2 * half)


def attend(q, k, v, scaling, mask=None):
    groups = int(q.shape[1]) // int(k.shape[1])
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    scores = (q @ k.transpose(-1, -2)) * scaling
    if mask is not None:
        scores = scores + mask
    return torch.softmax(scores, dim=-1) @ v


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.head = model.proj_out

    def forward(self, input_ids, *states):
        d = self.decoder
        n = len(d.layers)
        cross, past = states[:2 * n], states[2 * n:]
        t = input_ids.shape[1]
        p = past[0].shape[2]
        positions = (torch.arange(t) + p)[None]
        x = d.embed_tokens(input_ids)
        cos, sin = d.rotary_emb(x, positions)
        cos = interleave(cos)
        sin = interleave(sin)
        rot = cos.shape[-1]
        rows = torch.arange(t)[:, None] + p
        cols = torch.arange(p + t)[None, :]
        mask = torch.where(cols <= rows, 0.0, -1e9)[None, None]
        presents = []
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            heads, kv = a.config.num_attention_heads, a.config.num_key_value_heads
            h = layer.input_layernorm(x)
            q = a.q_proj(h).view(1, t, heads, a.head_dim).transpose(1, 2)
            k = a.k_proj(h).view(1, t, kv, a.head_dim).transpose(1, 2)
            v = a.v_proj(h).view(1, t, kv, a.head_dim).transpose(1, 2)
            q = torch.cat([q[..., :rot] * cos + rotate_half(q[..., :rot]) * sin, q[..., rot:]], dim=-1)
            k = torch.cat([k[..., :rot] * cos + rotate_half(k[..., :rot]) * sin, k[..., rot:]], dim=-1)
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            presents += [k, v]
            o = attend(q, k, v, a.scaling, mask).transpose(1, 2).reshape(1, t, -1)
            x = x + a.o_proj(o)
            c = layer.encoder_attn
            h = layer.post_attention_layernorm(x)
            q = c.q_proj(h).view(1, t, heads, c.head_dim).transpose(1, 2)
            o = attend(q, cross[2 * i], cross[2 * i + 1], c.scaling).transpose(1, 2).reshape(1, t, -1)
            x = x + c.o_proj(o)
            x = x + layer.mlp(layer.final_layernorm(x))
        x = d.norm(x)
        return (self.head(x).float(), *presents)


def asinh(x):
    # ONNX has Asinh, but PyTorch's exporter doesn't map it: the same function, written so it stays exact for large |x|.
    return torch.sign(x) * torch.log(x.abs() + torch.sqrt(x * x + 1))


def load(src: Path):
    from transformers import MoonshineStreamingForConditionalGeneration
    from transformers.models.moonshine_streaming import modeling_moonshine_streaming as m
    m.MoonshineStreamingAsinhCompression.forward = lambda self, x: asinh(torch.exp(self.log_k) * x)
    model = MoonshineStreamingForConditionalGeneration.from_pretrained(str(src), torch_dtype=torch.float32, attn_implementation='eager')
    return model.eval()


def export(src: Path, out: Path):
    model = load(src)
    cfg = model.config
    out.mkdir(parents=True, exist_ok=True)
    n = cfg.num_hidden_layers
    audio = torch.zeros(1, FRAME * 400)
    cross_names = [f'cross_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
    with torch.no_grad():
        torch.onnx.export(Encoder(model), (audio,), str(out / 'encoder.onnx'), input_names=['input_values'], output_names=cross_names,
                          dynamic_axes={'input_values': {1: 'samples'}, **{c: {2: 'frames'} for c in cross_names}}, opset_version=17, dynamo=False)
        cross = Encoder(model)(audio)
        past = [torch.zeros(1, cfg.num_key_value_heads, 3, cfg.head_dim) for _ in range(2 * n)]
        ids = torch.tensor([[1, 5]])
        past_names = [f'past_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
        present_names = [f'present_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
        axes = {'input_ids': {1: 'tokens'}, 'logits': {1: 'tokens'}}
        axes.update({c: {2: 'frames'} for c in cross_names})
        axes.update({c: {2: 'past'} for c in past_names})
        axes.update({c: {2: 'total'} for c in present_names})
        torch.onnx.export(Decoder(model), (ids, *cross, *past), str(out / 'decoder.onnx'),
                          input_names=['input_ids', *cross_names, *past_names], output_names=['logits', *present_names],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    for f in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json'):
        shutil.copy(src / f, out / f)
    print('exported', out)


#: At most this many tokens per second of audio (Moonshine's own limit, against runaway decoding).
TOKENS_PER_SECOND = 6.5


def onnx_transcribe(enc, dec, audio: np.ndarray, layers: int, kv: int, hd: int) -> list[int]:
    cross = enc.run(None, {'input_values': audio[None]})
    names = [f'cross_{kind}.{i}' for i in range(layers) for kind in ('key', 'value')]
    feeds = dict(zip(names, cross))
    past = {f'past_{kind}.{i}': np.zeros((1, kv, 0, hd), np.float32) for i in range(layers) for kind in ('key', 'value')}
    out: list[int] = []
    step = np.array([[1]], np.int64)
    for _ in range(int(np.ceil(len(audio) / 16000 * TOKENS_PER_SECOND)) + 10):
        res = dec.run(None, {'input_ids': step, **feeds, **past})
        nxt = int(np.argmax(res[0][0, -1]))
        for j, key in enumerate(f'past_{kind}.{i}' for i in range(layers) for kind in ('key', 'value')):
            past[key] = res[1 + j]
        if nxt == 2:
            break
        out.append(nxt)
        step = np.array([[nxt]], np.int64)
    return out


def check(src: Path, out: Path, clips: int = 73):
    import onnxruntime as ort
    from transformers import AutoTokenizer
    from asr_eval import librispeech, wer
    model = load(src)
    cfg = model.config
    tok = AutoTokenizer.from_pretrained(str(out))
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    enc = ort.InferenceSession(str(out / 'encoder.onnx'), opts, providers=['CPUExecutionProvider'])
    dec = ort.InferenceSession(str(out / 'decoder.onnx'), opts, providers=['CPUExecutionProvider'])
    refs, hf, ox = [], [], []
    for audio, text in librispeech(clips):
        audio = audio[: len(audio) // FRAME * FRAME].astype(np.float32)
        x = torch.from_numpy(audio)[None]
        with torch.no_grad():
            g = model.generate(input_values=x, attention_mask=torch.ones_like(x, dtype=torch.long),
                               max_new_tokens=int(np.ceil(len(audio) / 16000 * TOKENS_PER_SECOND)) + 10, do_sample=False, num_beams=1)
        hf.append(tok.decode(g[0], skip_special_tokens=True))
        ox.append(tok.decode(onnx_transcribe(enc, dec, audio, cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim), skip_special_tokens=True))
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
