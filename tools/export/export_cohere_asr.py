"""Cohere Transcribe 2 (Cohere; cohere-transcribe-2.0 and -nano, transformers' cohere_asr_v2) as two graphs for ONNX
Runtime Web:

- encoder.onnx: input_features [1, T, 128] (NeMo log-mel, normalized per band: parakeetFeatures in
  src/runtime/asr/features.ts; T = samples / 160, at most 35 s) -> cross_key.{i}, cross_value.{i} [1, heads, T', 128]
  for each decoder layer: the FastConformer encoder (8x subsampling), its projection to the decoder's width, and each
  decoder layer's cross-attention key (with its RMSNorm) and value projections, computed once per window.
- decoder.onnx: input_ids [1, T], the cross keys and values, past_key.{i} / past_value.{i} [1, kv_heads, P, 128] ->
  logits [1, T, vocab] (float32) and present_key.{i} / present_value.{i} [1, kv_heads, P + T, 128]. Rotary positions
  start at P, so the prompt runs as one pass and each later token as one step.

The decoder prompt is ▁ <|startofcontext|><|startoftranscript|><|pnc|><|verbatim or clean|><|language or unklang|>
(the processor's chat template); greedy decoding until <|endoftext|>. The model doesn't write the language it detects.
The token ids the engine needs are written to cohere.json. The word timestamp heads aren't exported.

    .cache/cohere-venv/bin/python export_cohere_asr.py export SRC OUT
    .cache/cohere-venv/bin/python export_cohere_asr.py export-part SRC OUT PART PARTS   (each PART in 0..PARTS, one process each)
    .cache/cohere-venv/bin/python export_cohere_asr.py merge SRC OUT PARTS              (after quantizing each part's encoder.onnx)
    .cache/cohere-venv/bin/python export_cohere_asr.py check SRC OUT [CLIPS]
    .cache/cohere-venv/bin/python export_cohere_asr.py samples SRC OUT

`check` transcribes the LibriSpeech clips (asr_eval.py) with transformers' generate and with the ONNX graphs on ONNX
Runtime's CPU (greedy, English, the same features), and prints both word error rates and how many transcripts differ.
`samples` does the same for the model card's FLEURS clips (tests/samples.json: two per language), in each language
and with the language detected. Both use encoder_q.onnx / decoder_q.onnx when they exist (quantize_int4.py's output).
The export needs transformers' main branch (cohere_asr_v2 isn't in a release yet): its own environment,
.cache/cohere-venv.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
LANGUAGES = ['ar', 'de', 'el', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'vi', 'zh']


def load(src: Path, dtype=torch.float32):
    from transformers import CohereAsrV2ForConditionalGeneration
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(str(src), dtype=dtype, attn_implementation='eager')
    return model.eval()


def rms(norm, x):
    return norm.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon))


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.layers = model.model.decoder.layers

    def forward(self, input_features):
        h = self.projector(self.encoder(input_features).last_hidden_state)
        b, t, _ = h.shape
        out = []
        for layer in self.layers:
            a = layer.encoder_attn
            k = rms(a.k_norm, a.k_proj(h).view(b, t, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(h).view(b, t, -1, a.head_dim).transpose(1, 2)
            out += [k, v]
        return tuple(out)


class EncoderPart(nn.Module):
    """Encoder blocks [start, stop): the first part reads the features (through the subsampler), the others the
    previous part's `hidden` [1, T', width]; the last also gives the cross keys and values (as Encoder). For models
    too big to export in one process (cohere-transcribe-2.0): each part is exported and quantized alone, then
    `merge` joins them into one graph."""

    def __init__(self, model, start: int, stop: int):
        super().__init__()
        self.enc = model.model.encoder
        self.start, self.stop = start, stop
        self.last = stop == len(self.enc.layers)
        self.cross = Encoder(model)

    def forward(self, x):
        enc = self.enc
        h = enc.subsampler(x) if self.start == 0 else x
        pe = enc.rotary_emb(h, torch.arange(h.shape[1])[None])
        for layer in enc.layers[self.start:self.stop]:
            h = layer(h, attention_mask=None, conv_mask=None, position_embeddings=pe)
        if not self.last:
            return h
        h = self.cross.projector(enc.out_norm(h))
        b, t, _ = h.shape
        out = []
        for layer in self.cross.layers:
            a = layer.encoder_attn
            out += [rms(a.k_norm, a.k_proj(h).view(b, t, -1, a.head_dim)).transpose(1, 2), a.v_proj(h).view(b, t, -1, a.head_dim).transpose(1, 2)]
        return tuple(out)


def export_part(src: Path, out: Path, part: int, parts: int):
    """One encoder part (0..parts-1) or, with part == parts, the decoder: loaded in bfloat16, only the modules the
    graph needs in float32, the rest dropped, so a process holds one part's float32 weights."""
    model = load(src, torch.bfloat16)
    layers, heads, kv_heads, hd = shape(model)
    enc = model.model.encoder
    blocks = len(enc.layers)
    cross_names = [f'cross_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    model.alignment_head = None
    with torch.no_grad():
        if part < parts:
            start, stop = blocks * part // parts, blocks * (part + 1) // parts
            for i in range(blocks):
                if not start <= i < stop:
                    enc.layers[i] = nn.Identity()
            if part:
                enc.subsampler = None
            model.model.decoder.embed_tokens = None
            model.proj_out = None
            model.float()
            exact_rope(enc.rotary_emb)
            width = model.config.encoder_config.hidden_size
            x = torch.randn(1, 1000, 128) if part == 0 else torch.randn(1, 125, width)
            last = stop == blocks
            # After the first part the input is the previous part's output: `hidden_in`, joined to it by `merge`.
            input_name = 'input_features' if part == 0 else 'hidden_in'
            names = cross_names if last else ['hidden']
            axes = {input_name: {1: 'frames'}} | ({n: {2: 'positions'} for n in names} if last else {'hidden': {1: 'positions'}})
            path = out / f'encoder.{part}' / 'encoder.onnx'
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(EncoderPart(model, start, stop), (x,), str(path), input_names=[input_name], output_names=names,
                              dynamic_axes=axes, opset_version=17, dynamo=False)
        else:
            model.model.encoder = None
            model.float()
            exact_rope(model.model.decoder.rotary_emb)
            cross = [torch.randn(1, heads, 125, hd) for _ in range(2 * layers)]
            export_decoder(model, out, cross, layers, kv_heads, hd)
    print('exported part', part, 'of', parts)


def exact_rope(rope):
    """The rotary frequencies as float32 computes them (loading in bfloat16 rounded them)."""
    rope.inv_freq = rope.compute_default_rope_parameters(rope.config)[0]


def merge(out: Path, parts: int, name: str = 'encoder_q.onnx', source: str = 'encoder_q.onnx'):
    """Joins the quantized encoder parts (encoder.{i}/encoder_q.onnx) into one graph with its weights in
    encoder.onnx.data (over 2 GB: protobuf's limit for one file)."""
    import onnx
    from onnx import compose
    # Joined by hand: onnx.compose.merge_models checks the model in memory, which fails past 2 GB.
    merged = None
    for i in range(parts):
        m = compose.add_prefix(onnx.load(str(out / f'encoder.{i}' / source)), f'p{i}/', rename_inputs=i > 0, rename_outputs=i < parts - 1)
        if merged is None:
            merged = m
            continue
        g, h = merged.graph, m.graph
        for node in h.node:
            for k, tensor in enumerate(node.input):
                if tensor == f'p{i}/hidden_in':
                    node.input[k] = f'p{i - 1}/hidden'
        g.node.extend(h.node)
        g.initializer.extend(h.initializer)
        g.value_info.extend(h.value_info)
        del g.output[:]
        g.output.extend(h.output)
        have = {(o.domain, o.version) for o in merged.opset_import}
        merged.opset_import.extend(o for o in m.opset_import if (o.domain, o.version) not in have)
    onnx.save(merged, str(out / name), save_as_external_data=True, all_tensors_to_one_file=True, location=Path(name).name.replace('_q', '') + '.data',
              size_threshold=1024)
    print('merged', out / name)


def attend(q, k, v, scale, mask=None):
    scores = (q @ k.transpose(-1, -2)) * scale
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
        x = d.embed_tokens(input_ids)
        positions = (torch.arange(t, device=input_ids.device) + p).float()
        freqs = positions[:, None] * d.rotary_emb.inv_freq[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[None, None], emb.sin()[None, None]
        # Causal over past + new: new token i sees every past one and new ones up to i.
        rows = torch.arange(t)[:, None] + p
        cols = torch.arange(p + t)[None, :]
        mask = torch.where(cols <= rows, 0.0, -1e9)[None, None]
        presents = []
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            h = rms(layer.input_layernorm, x)
            b = h.shape[0]
            q = rms(a.q_norm, a.q_proj(h).view(b, t, -1, a.head_dim)).transpose(1, 2)
            k = rms(a.k_norm, a.k_proj(h).view(b, t, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(h).view(b, t, -1, a.head_dim).transpose(1, 2)
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            k = torch.cat([past[2 * i], k], dim=2)
            v = torch.cat([past[2 * i + 1], v], dim=2)
            presents += [k, v]
            groups = a.num_key_value_groups
            o = attend(q, k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1), a.scaling, mask)
            x = x + a.o_proj(o.transpose(1, 2).reshape(b, t, -1))
            c = layer.encoder_attn
            h = rms(layer.post_attention_layernorm, x)
            q = rms(c.q_norm, c.q_proj(h).view(b, t, -1, c.head_dim)).transpose(1, 2)
            o = attend(q, cross[2 * i], cross[2 * i + 1], c.scaling)
            x = x + c.o_proj(o.transpose(1, 2).reshape(b, t, -1))
            x = x + layer.mlp(rms(layer.final_layernorm, x))
        x = rms(d.norm, x)
        return (self.proj(x).float(), *presents)


def shape(model):
    dc = model.config.decoder_config
    return dc.num_hidden_layers, dc.num_attention_heads, dc.num_key_value_heads, dc.head_dim


def token_ids(src: Path) -> dict:
    tok = json.loads((src / 'tokenizer.json').read_text())
    added = {a['content']: a['id'] for a in tok['added_tokens']}
    gen = json.loads((src / 'generation_config.json').read_text())
    return {
        'decoder_start_token_id': gen['decoder_start_token_id'],
        'eos_token_id': gen['eos_token_id'],
        'max_length': gen.get('max_length', 512),
        'prefix': [added['<|startofcontext|>'], added['<|startoftranscript|>'], added['<|pnc|>']],
        'modes': {m: added[f'<|{m}|>'] for m in ('verbatim', 'clean')},
        'languages': {lang: added[f'<|{lang}|>'] for lang in LANGUAGES},
        'unknown_language': added['<|unklang|>'],
    }


def export(src: Path, out: Path):
    model = load(src)
    layers, heads, kv_heads, hd = shape(model)
    out.mkdir(parents=True, exist_ok=True)
    feats = torch.randn(1, 1000, 128)
    cross_names = [f'cross_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    (out / 'encoder').mkdir(exist_ok=True)
    (out / 'decoder').mkdir(exist_ok=True)
    with torch.no_grad():
        axes = {'input_features': {1: 'frames'}, **{n: {2: 'positions'} for n in cross_names}}
        torch.onnx.export(Encoder(model), (feats,), str(out / 'encoder' / 'encoder.onnx'), input_names=['input_features'],
                          output_names=cross_names, dynamic_axes=axes, opset_version=17, dynamo=False)
        export_decoder(model, out, Encoder(model)(feats), layers, kv_heads, hd)
    configs(src, out)
    print('exported', out)


def export_decoder(model, out: Path, cross, layers: int, kv_heads: int, hd: int):
    cross_names = [f'cross_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    past = [torch.zeros(1, kv_heads, 3, hd) for _ in range(2 * layers)]
    ids = torch.tensor([[13764, 7, 4]])
    past_names = [f'past_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    present_names = [f'present_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    axes = {'input_ids': {1: 'tokens'}, 'logits': {1: 'tokens'}}
    for name in cross_names:
        axes[name] = {2: 'positions'}
    for name in past_names:
        axes[name] = {2: 'past'}
    for name in present_names:
        axes[name] = {2: 'total'}
    (out / 'decoder').mkdir(parents=True, exist_ok=True)
    torch.onnx.export(Decoder(model), (ids, *cross, *past), str(out / 'decoder' / 'decoder.onnx'),
                      input_names=['input_ids', *cross_names, *past_names], output_names=['logits', *present_names],
                      dynamic_axes=axes, opset_version=17, dynamo=False)


def configs(src: Path, out: Path):
    (out / 'cohere.json').write_text(json.dumps(token_ids(src), indent=1) + '\n')
    for f in ('tokenizer.json', 'tokenizer_config.json', 'config.json', 'generation_config.json', 'processor_config.json', 'chat_template.jinja'):
        shutil.copy(src / f, out / f)


def prompt(ids: dict, language: str | None, mode: str = 'verbatim') -> list[int]:
    lang = ids['languages'][language] if language else ids['unknown_language']
    return [ids['decoder_start_token_id'], *ids['prefix'], ids['modes'][mode], lang]


def onnx_transcribe(enc, dec, feats: np.ndarray, ids: dict, layers: int, kv_heads: int, hd: int, language: str | None) -> list[int]:
    cross = enc.run(None, {'input_features': feats})
    names = [f'cross_{kv}.{i}' for i in range(layers) for kv in ('key', 'value')]
    feeds = dict(zip(names, cross))
    past = {f'past_{kv}.{i}': np.zeros((1, kv_heads, 0, hd), np.float32) for i in range(layers) for kv in ('key', 'value')}
    start = prompt(ids, language)
    out: list[int] = []
    step = np.array([start], np.int64)
    for _ in range(ids['max_length'] - len(start)):
        res = dec.run(None, {'input_ids': step, **feeds, **past})
        nxt = int(np.argmax(res[0][0, -1]))
        for j, (i, kv) in enumerate((i, kv) for i in range(layers) for kv in ('key', 'value')):
            past[f'past_{kv}.{i}'] = res[1 + j]
        if nxt == ids['eos_token_id']:
            break
        out.append(nxt)
        step = np.array([[nxt]], np.int64)
    return out


def sessions(out: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    enc_path = out / 'encoder_q.onnx' if (out / 'encoder_q.onnx').exists() else out / 'encoder' / 'encoder.onnx'
    dec_path = out / 'decoder_q.onnx' if (out / 'decoder_q.onnx').exists() else out / 'decoder' / 'decoder.onnx'
    print('graphs:', enc_path.name, dec_path.name)
    return (ort.InferenceSession(str(enc_path), opts, providers=['CPUExecutionProvider']),
            ort.InferenceSession(str(dec_path), opts, providers=['CPUExecutionProvider']))


class Pair:
    """transformers and the ONNX graphs on the same features (the feature extractor's, dither included)."""

    def __init__(self, src: Path, out: Path):
        from transformers import AutoProcessor
        self.model = load(src)
        self.proc = AutoProcessor.from_pretrained(str(src))
        self.ids = json.loads((out / 'cohere.json').read_text())
        self.shape = shape(self.model)
        self.enc, self.dec = sessions(out)

    def both(self, audio: np.ndarray, language: str | None) -> tuple[str, str]:
        inputs = self.proc.apply_transcription_request(audio, language=language)
        assert len(inputs['audio_chunk_index']) == 1, 'clips up to 35 s'
        with torch.no_grad():
            g = self.model.generate(**inputs, num_beams=1, do_sample=False)
        hf = self.proc.decode(g, skip_special_tokens=True)[0]
        valid = int(inputs['attention_mask'][0].sum())
        feats = inputs['input_features'][:, :valid].numpy().astype(np.float32)
        layers, _, kv_heads, hd = self.shape
        tokens = onnx_transcribe(self.enc, self.dec, feats, self.ids, layers, kv_heads, hd, language)
        ox = self.proc.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return hf.strip(), ox


def check(src: Path, out: Path, clips: int = 73):
    from asr_eval import librispeech, wer
    pair = Pair(src, out)
    refs, hf, ox = [], [], []
    for audio, text in librispeech(clips):
        a, b = pair.both(audio, 'en')
        hf.append(a)
        ox.append(b)
        refs.append(text)
    differ = sum(a != b for a, b in zip(hf, ox))
    print(f'clips {len(refs)}: transformers WER {wer(refs, hf):.4f}, onnx WER {wer(refs, ox):.4f}, transcripts differ {differ}')
    for a, b in list((a, b) for a, b in zip(hf, ox) if a != b)[:3]:
        print('  hf:', a, '\n  ox:', b)


def samples(src: Path, out: Path):
    import soundfile as sf
    pair = Pair(src, out)
    data = json.loads((src / 'tests' / 'samples.json').read_text())
    same = total = 0
    refs, hf, ox = [], [], []
    for s in data['samples']:
        path = src / 'tests' / s['audio']
        if not path.exists():
            continue
        audio, sr = sf.read(str(path), dtype='float32')
        assert sr == 16000
        for language in (s['language'], None):
            a, b = pair.both(audio, language)
            total += 1
            same += a == b
            refs.append(s['reference'])
            hf.append(a)
            ox.append(b)
            print(f"{s['language']} {'given' if language else 'detected'} {'same' if a == b else 'DIFFERS'}: {b[:90]}")
            if a != b:
                print('   hf:', a[:90])
    print(f'{same}/{total} transcripts the same; character error rate vs the references: transformers {cer(refs, hf):.4f}, '
          f'onnx {cer(refs, ox):.4f}')


def cer(refs: list[str], hyps: list[str]) -> float:
    """Character error rate over every clip, without case, punctuation or spaces (any script)."""
    import unicodedata
    import jiwer

    def plain(text: str) -> str:
        text = unicodedata.normalize('NFKC', text).casefold()
        return ''.join(c for c in text if unicodedata.category(c)[0] in 'LN')
    return jiwer.cer([plain(r) for r in refs], [plain(h) for h in hyps])


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    cmd, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if cmd == 'export':
        export(src, out)
    elif cmd == 'export-part':
        # export-part SRC OUT PART PARTS (PART == PARTS: the decoder and the configs)
        part, parts = int(sys.argv[4]), int(sys.argv[5])
        export_part(src, out, part, parts)
        if part == parts:
            configs(src, out)
    elif cmd == 'merge':
        merge(out, int(sys.argv[4]))
    elif cmd == 'check':
        check(src, out, int(sys.argv[4]) if len(sys.argv) > 4 else 73)
    elif cmd == 'samples':
        samples(src, out)
