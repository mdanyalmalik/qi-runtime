"""Qwen3-ASR (Qwen; 0.6B, 1.7B; transformers' Qwen/Qwen3-ASR-*-hf checkpoints) as graphs for ONNX Runtime Web:

- audio.onnx: input_features [1, 128, F] (Whisper's 128-band log-mel, src/runtime/asr/features.ts, F a multiple of
  100 frames) and valid_frames [1] (int64: frames of audio, the rest padding) -> audio_embeds [1, N, hidden]: the
  audio encoder (1 s chunks through three stride-2 convolutions, 13 positions each, attention within 8 s windows,
  as transformers runs it) and the projector into the language model's width. N = 13 per full second.
- embed.onnx: input_ids [1, T] -> embeds [1, T, hidden] (the language model's token embeddings).
- lm/: the Qwen3 language model, built by ONNX Runtime GenAI's model builder from inputs_embeds (int4, k-quant,
  float16 KV cache): `hf` writes it as a Qwen3ForCausalLM checkpoint, `lm` runs the builder.

The prompt (src/runtime/asr/asr-engine.ts): <|im_start|>system\\n<|im_end|>\\n<|im_start|>user\\n<|audio_start|>
then N <|audio_pad|> (replaced by audio_embeds) <|audio_end|><|im_end|>\\n<|im_start|>assistant\\n, followed by
"language English<asr_text>" when the language is given; otherwise the model writes that line itself.

    tools/export/.venv/bin/python tools/export/export_qwen3_asr.py audio|embed|hf|lm SRC OUT
    tools/export/.venv/bin/python tools/export/export_qwen3_asr.py check SRC OUT [CLIPS]
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CHUNK = 100


def load(src: Path):
    from transformers import Qwen3ASRForConditionalGeneration
    return Qwen3ASRForConditionalGeneration.from_pretrained(str(src), torch_dtype=torch.float32, attn_implementation='eager').eval()


def post_cnn(n):
    for _ in range(3):
        n = torch.where(n > 0, torch.div(n - 1, 2, rounding_mode='floor') + 1, torch.zeros_like(n))
    return n


class Audio(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.enc = model.model.audio_tower
        self.proj = model.model.multi_modal_projector
        c = self.enc.config
        # Attention windows after the convolutions: 13 positions per chunk times n_window_infer / chunk (8 s).
        self.window = 13 * (c.n_window_infer // (2 * c.n_window))

    def forward(self, input_features, valid_frames):
        e = self.enc
        mels = input_features.shape[1]
        chunks = input_features.shape[2] // CHUNK
        x = input_features.reshape(1, mels, chunks, CHUNK).permute(0, 2, 1, 3).reshape(chunks, 1, mels, CHUNK)
        x = F.gelu(e.conv2d1(x))
        x = F.gelu(e.conv2d2(x))
        x = F.gelu(e.conv2d3(x))
        c, ch, f, t = x.shape
        x = e.conv_out(x.permute(0, 3, 1, 2).reshape(c, t, ch * f))
        x = x + e.positional_embedding.positional_embedding[:t][None]
        starts = torch.arange(chunks) * CHUNK
        lengths = torch.clamp(valid_frames - starts, 0, CHUNK)
        keep = torch.arange(t)[None, :] < post_cnn(lengths)[:, None]
        h = torch.index_select(x.reshape(-1, x.shape[-1]), 0, keep.flatten().nonzero().squeeze(-1))
        n = h.shape[0]
        win = torch.div(torch.arange(n), self.window, rounding_mode='floor')
        mask = torch.where(win[:, None] == win[None, :], 0.0, -1e9)[None, None]
        for layer in e.layers:
            a = layer.self_attn
            r = layer.self_attn_layer_norm(h)
            q = a.q_proj(r).reshape(n, a.num_heads, -1).transpose(0, 1)[None]
            k = a.k_proj(r).reshape(n, a.num_heads, -1).transpose(0, 1)[None]
            v = a.v_proj(r).reshape(n, a.num_heads, -1).transpose(0, 1)[None]
            o = torch.softmax((q @ k.transpose(-1, -2)) * a.scaling + mask, dim=-1) @ v
            h = h + a.out_proj(o[0].transpose(0, 1).reshape(n, -1))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        h = e.ln_post(h)
        return self.proj(h)[None]


class Embed(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.table = model.model.language_model.embed_tokens

    def forward(self, input_ids):
        return self.table(input_ids)


def export_audio(src: Path, out: Path):
    model = load(src)
    out.mkdir(parents=True, exist_ok=True)
    feats = torch.zeros(1, 128, 3 * CHUNK)
    with torch.no_grad():
        torch.onnx.export(Audio(model), (feats, torch.tensor([250])), str(out / 'audio.onnx'), input_names=['input_features', 'valid_frames'],
                          output_names=['audio_embeds'], dynamic_axes={'input_features': {2: 'frames'}, 'audio_embeds': {1: 'positions'}},
                          opset_version=17, dynamo=False)
    print('exported', out / 'audio.onnx')


def export_embed(src: Path, out: Path):
    model = load(src)
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(Embed(model), (torch.tensor([[1, 2, 3]]),), str(out / 'embed.onnx'), input_names=['input_ids'], output_names=['embeds'],
                          dynamic_axes={'input_ids': {1: 'tokens'}, 'embeds': {1: 'tokens'}}, opset_version=17, dynamo=False)
    print('exported', out / 'embed.onnx')


def hf(src: Path, out: Path):
    """The language model alone as a Qwen3ForCausalLM checkpoint (the builder's input)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    cfg = json.loads((src / 'config.json').read_text())
    text = cfg['text_config']
    tensors = {}
    for path in sorted(src.glob('*.safetensors')):
        with safe_open(str(path), 'pt') as f:
            for k in f.keys():
                if k.startswith('model.language_model.'):
                    tensors['model.' + k[len('model.language_model.'):]] = f.get_tensor(k)
                elif k == 'lm_head.weight':
                    tensors[k] = f.get_tensor(k)
    tensors.setdefault('lm_head.weight', tensors['model.embed_tokens.weight'].clone())
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / 'model.safetensors'))
    config = {**text, 'architectures': ['Qwen3ForCausalLM'], 'model_type': 'qwen3', 'tie_word_embeddings': False,
              'torch_dtype': 'bfloat16', 'bos_token_id': 151643, 'eos_token_id': [151643, 151645]}
    config['rope_theta'] = text.get('rope_parameters', {}).get('rope_theta', text.get('rope_theta'))
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    for f in ('tokenizer_config.json', 'vocab.json', 'merges.txt', 'tokenizer.json', 'generation_config.json'):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    print('wrote', out)


def lm(src: Path, out: Path, ep: str = 'webgpu'):
    """ONNX Runtime GenAI's builder on the checkpoint `hf` wrote (SRC here): int4 k-quant (QI_RTN=1: round to nearest, which
    needs far less memory: 1.7B's k-quant outgrew this Mac), inputs_embeds. `lmcpu` builds the
    same for ONNX Runtime's CPU, for `check`: the WebGPU graph's GroupQueryAttention carries Qwen3's per-head q/k norms,
    which only the CUDA and WebGPU backends run."""
    work = out.parent / (out.name + '-work')
    subprocess.run([HERE / 'guarded.sh', HERE / '.venv/bin/python', '-m', 'onnxruntime_genai.models.builder', '-i', str(src), '-o', str(out),
                    '-p', 'int4', '-e', ep, '-c', str(work), '--extra_options', *([] if os.environ.get('QI_RTN') else ['algo_config=k_quant']),
                    'block_size=32', 'exclude_embeds=true'], check=True)
    shutil.rmtree(work, ignore_errors=True)


def prompt_ids(tok, n_audio: int, language: str | None) -> list[int]:
    text = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>' + '<|audio_pad|>' * n_audio + '<|audio_end|><|im_end|>\n<|im_start|>assistant\n'
    if language:
        text += f'language {language}<asr_text>'
    return tok.encode(text, add_special_tokens=False)


def parse(text: str) -> str:
    marker = '<asr_text>'
    return text.split(marker, 1)[1].strip() if marker in text else text.strip()


def check(src: Path, out: Path, clips: int = 73):
    """transformers' generate vs the ONNX graphs on ONNX Runtime's CPU (English given, greedy)."""
    import onnxruntime as ort
    from transformers import AutoProcessor
    from asr_eval import librispeech, wer
    model = load(src)
    proc = AutoProcessor.from_pretrained(str(src))
    tok = proc.tokenizer
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    audio_s = ort.InferenceSession(str(out / 'audio.onnx'), opts, providers=['CPUExecutionProvider'])
    embed_s = ort.InferenceSession(str(out / 'embed.onnx'), opts, providers=['CPUExecutionProvider'])
    lm_dir = out / 'lm-cpu' if (out / 'lm-cpu').exists() else out / 'lm'
    lm_s = ort.InferenceSession(str(lm_dir / 'model.onnx'), opts, providers=['CPUExecutionProvider'])
    lm_inputs = {i.name: i for i in lm_s.get_inputs()}
    kv_names = [n for n in lm_inputs if n.startswith('past_key_values')]
    layers = len(kv_names) // 2
    text_cfg = model.config.text_config
    audio_id = model.config.audio_token_id
    eos = {151643, 151645}
    refs, hf_out, ox = [], [], []
    for audio, ref in librispeech(clips):
        inputs = proc.apply_transcription_request(audio, language='English', return_tensors='pt')
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1)
        hf_out.append(parse(tok.decode(g[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)))
        feats = inputs['input_features'].numpy().astype(np.float32)
        valid = int(inputs['input_features_mask'].sum())
        frames = -(-valid // CHUNK) * CHUNK
        a = audio_s.run(None, {'input_features': feats[:, :, :frames], 'valid_frames': np.array([valid], np.int64)})[0]
        ids = prompt_ids(tok, a.shape[1], 'English')
        assert ids == inputs['input_ids'][0].tolist(), 'prompt differs from the processor'
        e = embed_s.run(None, {'input_ids': np.array([ids], np.int64)})[0]
        pos = [i for i, t in enumerate(ids) if t == audio_id]
        e[0, pos] = a[0]
        kv_dtype = np.float16 if lm_inputs[kv_names[0]].type == 'tensor(float16)' else np.float32
        past = {n: np.zeros((1, text_cfg.num_key_value_heads, 0, text_cfg.head_dim), kv_dtype) for n in kv_names}
        x, length, out_ids = e, 0, []
        for _ in range(256):
            length += x.shape[1]
            res = lm_s.run(None, {'inputs_embeds': x.astype(np.float16 if lm_inputs['inputs_embeds'].type == 'tensor(float16)' else np.float32),
                                  'attention_mask': np.ones((1, length), np.int64), **past})
            outs = {o.name: v for o, v in zip(lm_s.get_outputs(), res)}
            nxt = int(np.argmax(outs['logits'][0, -1]))
            for i in range(layers):
                past[f'past_key_values.{i}.key'] = outs[f'present.{i}.key']
                past[f'past_key_values.{i}.value'] = outs[f'present.{i}.value']
            if nxt in eos:
                break
            out_ids.append(nxt)
            x = embed_s.run(None, {'input_ids': np.array([[nxt]], np.int64)})[0]
        ox.append(parse(tok.decode(out_ids, skip_special_tokens=True)))
        refs.append(ref)
    differ = sum(a.strip() != b.strip() for a, b in zip(hf_out, ox))
    print(f'clips {len(refs)}: transformers WER {wer(refs, hf_out):.4f}, onnx WER {wer(refs, ox):.4f}, transcripts differ {differ}')
    for a, b in list((a, b) for a, b in zip(hf_out, ox) if a.strip() != b.strip())[:3]:
        print('  hf:', a, '\n  ox:', b)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    cmd, src, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    {'audio': export_audio, 'embed': export_embed, 'hf': hf, 'lm': lm, 'lmcpu': lambda s, o: lm(s, o, 'cpu')}.get(cmd, lambda s, o: check(s, o, int(sys.argv[4]) if len(sys.argv) > 4 else 73))(src, out)
