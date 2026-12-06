"""Whisper (OpenAI; transformers' checkpoints, any size) as two graphs for ONNX Runtime Web:

- encoder.onnx: input_features [1, mels, 3000] (log-mel of 30 s, src/runtime/asr/features.ts) -> cross_key.{i},
  cross_value.{i} [1, heads, 1500, head_dim] for each decoder layer: the encoder's output already through each
  decoder layer's cross-attention key and value projections, computed once per 30 s window.
- decoder.onnx: input_ids [1, T], the cross keys and values, past_key.{i} / past_value.{i} [1, heads, P, head_dim]
  -> logits [1, T, vocab] (float32) and present_key.{i} / present_value.{i} [1, heads, P + T, head_dim]. Positions
  start at P (the learned position table), so the forced prefix runs as one pass and each later token as one step.

Both are float32 here; quantize_int4.py then stores the MatMul weights in fewer bits (see the catalogue entry for
each size's choice, measured with `check`). The tokenizer is written as tokenizer.json (the fast tokenizer's).

    tools/export/.venv/bin/python tools/export/export_whisper.py export SRC OUT
    tools/export/.venv/bin/python tools/export/export_whisper.py check SRC OUT [CLIPS]

`check` transcribes the LibriSpeech clips (asr_eval.py) with transformers' generate and with the ONNX graphs on
ONNX Runtime's CPU (greedy, English, no timestamps, the same features), and prints both word error rates and how many
transcripts differ.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.layers = model.model.decoder.layers

    def forward(self, input_features):
        h = self.encoder(input_features).last_hidden_state
        out = []
        for layer in self.layers:
            a = layer.encoder_attn
            b, t, _ = h.shape
            k = a.k_proj(h).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
            v = a.v_proj(h).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
            out += [k, v]
        return tuple(out)


def attend(q, k, v, mask=None):
    scores = q @ k.transpose(-1, -2)
    if mask is not None:
        scores = scores + mask
    return torch.softmax(scores, dim=-1) @ v


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj = model.proj_out

    def forward(self, input_ids, *states):
        d = self.decoder
        n = len(d.layers)
        cross, past = states[:2 * n], states[2 * n:]
        t = input_ids.shape[1]
        p = past[0].shape[2]
        positions = torch.arange(t, device=input_ids.device) + p
        x = d.embed_tokens(input_ids) + d.embed_positions.weight[positions][None]
        # Causal over past + new: new token i sees every past one and new ones up to i.
        rows = torch.arange(t)[:, None] + p
        cols = torch.arange(p + t)[None, :]
        mask = torch.where(cols <= rows, 0.0, -1e9)[None, None]
        presents = []
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            h = layer.self_attn_layer_norm(x)
            b = h.shape[0]
            q = (a.q_proj(h) * a.scaling).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
            k = a.k_proj(h).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
            v = a.v_proj(h).view(b, t, a.num_heads, a.head_dim).transpose(1, 2)
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            presents += [k, v]
            o = attend(q, k, v, mask).transpose(1, 2).reshape(b, t, -1)
            x = x + a.out_proj(o)
            c = layer.encoder_attn
            h = layer.encoder_attn_layer_norm(x)
            q = (c.q_proj(h) * c.scaling).view(b, t, c.num_heads, c.head_dim).transpose(1, 2)
            o = attend(q, cross[2 * i], cross[2 * i + 1]).transpose(1, 2).reshape(b, t, -1)
            x = x + c.out_proj(o)
            h = layer.final_layer_norm(x)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(h)))
        x = d.layer_norm(x)
        return (self.proj(x).float(), *presents)


def load(src: Path):
    from transformers import WhisperForConditionalGeneration
    model = WhisperForConditionalGeneration.from_pretrained(str(src), torch_dtype=torch.float32, attn_implementation='eager')
    return model.eval()


def export(src: Path, out: Path):
    model = load(src)
    cfg = model.config
    out.mkdir(parents=True, exist_ok=True)
    n, heads = cfg.decoder_layers, cfg.decoder_attention_heads
    hd = cfg.d_model // heads
    feats = torch.zeros(1, cfg.num_mel_bins, 3000)
    cross_names = [f'cross_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
    # Each graph in its own folder: past 2 GB (large-v3) PyTorch writes every weight as a file beside the graph, and
    # its generated names (onnx::MatMul_…) repeat between graphs. Moved up once quantize_int4.py has made them small.
    (out / 'encoder').mkdir(exist_ok=True)
    (out / 'decoder').mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(Encoder(model), (feats,), str(out / 'encoder' / 'encoder.onnx'), input_names=['input_features'],
                          output_names=cross_names, opset_version=17, dynamo=False)
        cross = Encoder(model)(feats)
        past = [torch.zeros(1, heads, 3, hd) for _ in range(2 * n)]
        ids = torch.tensor([[50258, 50259]])
        past_names = [f'past_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
        present_names = [f'present_{kv}.{i}' for i in range(n) for kv in ('key', 'value')]
        axes = {'input_ids': {1: 'tokens'}, 'logits': {1: 'tokens'}}
        for name in past_names:
            axes[name] = {2: 'past'}
        for name in present_names:
            axes[name] = {2: 'total'}
        torch.onnx.export(Decoder(model), (ids, *cross, *past), str(out / 'decoder' / 'decoder.onnx'),
                          input_names=['input_ids', *cross_names, *past_names], output_names=['logits', *present_names],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    from transformers import WhisperTokenizerFast
    WhisperTokenizerFast.from_pretrained(str(src)).save_pretrained(str(out))
    for f in ('config.json', 'generation_config.json', 'preprocessor_config.json'):
        shutil.copy(src / f, out / f)
    for f in ('vocab.json', 'merges.txt', 'added_tokens.json', 'special_tokens_map.json'):
        (out / f).unlink(missing_ok=True)
    print('exported', out)


def prefix(gen: dict, language: str = 'en') -> list[int]:
    lang = gen['lang_to_id'][f'<|{language}|>']
    return [gen['decoder_start_token_id'], lang, gen['task_to_id']['transcribe'], gen['no_timestamps_token_id']]


def onnx_transcribe(enc, dec, feats: np.ndarray, gen: dict, layers: int, heads: int, hd: int, max_new=224) -> list[int]:
    cross = enc.run(None, {'input_features': feats})
    names = [f'cross_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    feeds = dict(zip(names, cross))
    past = {f'past_{kv}.{i}': np.zeros((1, heads, 0, hd), np.float32) for i in range(layers) for kv in ('key', 'value')}
    ids = prefix(gen)
    suppress = set(gen.get('suppress_tokens', []))
    begin = set(gen.get('begin_suppress_tokens', []))
    eot = gen['eos_token_id']
    out: list[int] = []
    step = np.array([ids], np.int64)
    for _ in range(max_new):
        res = dec.run(None, {'input_ids': step, **feeds, **past})
        logits = res[0][0, -1].copy()
        logits[list(suppress)] = -np.inf
        if not out:
            logits[list(begin)] = -np.inf
        nxt = int(np.argmax(logits))
        for j, (i, kv) in enumerate((i, kv) for i in range(layers) for kv in ('key', 'value')):
            past[f'past_{kv}.{i}'] = res[1 + j]
        if nxt == eot:
            break
        out.append(nxt)
        step = np.array([[nxt]], np.int64)
    return out


def check(src: Path, out: Path, clips: int = 73):
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor, WhisperTokenizerFast
    from asr_eval import librispeech, wer
    model = load(src)
    cfg = model.config
    fe = WhisperFeatureExtractor.from_pretrained(str(src))
    tok = WhisperTokenizerFast.from_pretrained(str(out))
    gen = json.loads((out / 'generation_config.json').read_text())
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    enc_path = out / 'encoder_q.onnx' if (out / 'encoder_q.onnx').exists() else out / 'encoder.onnx'
    dec_path = out / 'decoder_q.onnx' if (out / 'decoder_q.onnx').exists() else out / 'decoder.onnx'
    enc = ort.InferenceSession(str(enc_path), opts, providers=['CPUExecutionProvider'])
    dec = ort.InferenceSession(str(dec_path), opts, providers=['CPUExecutionProvider'])
    print('graphs:', enc_path.name, dec_path.name)
    hd = cfg.d_model // cfg.decoder_attention_heads
    refs, hf, ox = [], [], []
    for audio, text in librispeech(clips):
        feats = fe(audio, sampling_rate=16000, return_tensors='np').input_features.astype(np.float32)
        with torch.no_grad():
            g = model.generate(torch.from_numpy(feats), language='en', task='transcribe', num_beams=1, do_sample=False)
        hf.append(tok.decode(g[0], skip_special_tokens=True))
        ox.append(tok.decode(onnx_transcribe(enc, dec, feats, gen, cfg.decoder_layers, cfg.decoder_attention_heads, hd),
                             skip_special_tokens=True))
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
