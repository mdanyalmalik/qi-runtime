"""Exports FLUX.2 klein 4B's VAE encoder (AutoencoderKLFlux2) to ONNX for the image engine's reference images (image
editing). The graph computes what diffusers' Flux2KleinPipeline._encode_vae_image does with sample_mode="argmax":

    image [1, 3, height, width] float32, pixels in [-1, 1], height and width multiples of 16
    → encoder → quant_conv → the distribution's mode (the first latent_channels channels of the moments)
    → _patchify_latents (2×2 patches into 4 × latent_channels = 128 channels, the pipeline's channel order)
    → (x - bn.running_mean) / sqrt(bn.running_var + batch_norm_eps)
    → latents [1, 128, height / 16, width / 16] float32

The weights stay float32 (the encoder runs once per reference image). Opset 17, so GroupNorm becomes
InstanceNormalization; the mid-block attention is plain MatMul/Softmax. Only the vae/ files of the source repo are
downloaded (about 170 MB).

    tools/export/.venv/bin/python tools/export/export_flux2_vae_encoder.py export [--out DIR]
    tools/export/.venv/bin/python tools/export/export_flux2_vae_encoder.py check [--out DIR]

`check` runs the diffusers reference (the pipeline's own _encode_vae_image and _patchify_latents on an unmodified VAE)
and ONNX Runtime (CPU) on deterministic test images at several sizes, prints the errors, and writes the 64×64 fixture
for the TypeScript side to src/runtime/image/__fixtures__/flux2-vae-encoder/ (and the 256×384 test image to the out dir).
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import torch
from diffusers import AutoencoderKLFlux2
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = HERE / '.cache' / 'hf' / 'FLUX.2-klein-4B'
SOURCE = 'black-forest-labs/FLUX.2-klein-4B'
REVISION = 'e7b7dc27f91deacad38e78976d1f2b499d76a294'
FILES = ['vae/config.json', 'vae/diffusion_pytorch_model.safetensors']
OUT = HERE / 'out' / 'FLUX.2-klein-4B-vae-encoder'
FIXTURES = ROOT / 'src' / 'runtime' / 'image' / '__fixtures__' / 'flux2-vae-encoder'
OPSET = 17
TRACE_SIZE = (64, 64)
CHECK_SIZES = [(64, 64), (256, 384), (80, 112)]
TOLERANCE = 1e-3  # max abs error relative to max |reference latent|
ALLOWED_OPS = {
    'Conv', 'InstanceNormalization', 'Reshape', 'Transpose', 'MatMul', 'Softmax', 'Pad', 'Add', 'Sub', 'Mul', 'Div',
    'Sigmoid', 'Constant', 'Shape', 'Gather', 'Slice', 'Concat', 'Unsqueeze', 'Squeeze', 'Cast', 'Sqrt', 'Identity',
    'ConstantOfShape', 'Expand', 'Range', 'Equal', 'Where', 'Floor', 'Split',
}


def load_vae() -> AutoencoderKLFlux2:
    for f in FILES:
        if not (SRC / f).exists():
            hf_hub_download(SOURCE, f, revision=REVISION, local_dir=SRC)
    vae = AutoencoderKLFlux2.from_pretrained(SRC / 'vae', torch_dtype=torch.float32).eval()
    cfg = vae.config
    assert vae.bn.running_mean.numel() == 4 * cfg.latent_channels, (vae.bn.running_mean.shape, cfg.latent_channels)
    return vae


class Encoder(torch.nn.Module):
    """encoder → quant_conv → mode → patchify → batch-norm normalisation, as Flux2KleinPipeline._encode_vae_image.
    Calls the submodules directly: AutoencoderKLFlux2.encode carries a forward hook and a tiling branch."""

    def __init__(self, vae: AutoencoderKLFlux2):
        super().__init__()
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.channels = vae.config.latent_channels
        mean = vae.bn.running_mean.view(1, -1, 1, 1).float()
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).float()
        self.register_buffer('bn_mean', mean.clone())
        self.register_buffer('bn_std', std.clone())

    def forward(self, image):
        moments = self.encoder(image)
        if self.quant_conv is not None:
            moments = self.quant_conv(moments)
        mode = moments[:, : self.channels]  # DiagonalGaussianDistribution.mode() is the mean half
        latents = Flux2KleinPipeline._patchify_latents(mode)
        return (latents - self.bn_mean) / self.bn_std


def export(out: Path):
    vae = load_vae()
    vae.set_default_attn_processor()  # explicit baddbmm/softmax attention instead of scaled_dot_product_attention
    model = Encoder(vae).eval()
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'vae_encoder.onnx'
    with torch.no_grad():
        torch.onnx.export(
            model, (torch.zeros(1, 3, *TRACE_SIZE),), str(path), input_names=['image'], output_names=['latents'],
            dynamic_axes={'image': {2: 'height', 3: 'width'}, 'latents': {2: 'latent_height', 3: 'latent_width'}},
            opset_version=OPSET, dynamo=False,
        )
    m = onnx.load(str(path))
    dims = m.graph.output[0].type.tensor_type.shape.dim  # the exporter leaves batch and channels symbolic
    dims[0].dim_value, dims[1].dim_value = 1, model.bn_mean.shape[1]
    onnx.save(m, str(path))
    onnx.checker.check_model(m)
    ops = Counter(n.op_type for n in m.graph.node)
    print('ops', dict(sorted(ops.items())))
    unexpected = set(ops) - ALLOWED_OPS
    if unexpected:
        print('unexpected ops', sorted(unexpected))
    for v in [*m.graph.input, *m.graph.output]:
        dims = [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
        print(v.name, dims)
    data = path.read_bytes()
    print('saved', path, len(data), 'bytes', 'sha256', hashlib.sha256(data).hexdigest())


def test_image(height: int, width: int) -> np.ndarray:
    """Deterministic [1, 3, H, W] float32 in [-1, 1]: gradients, a checkerboard, rings and a little seeded noise."""
    y, x = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing='ij')
    checker = ((np.floor(y * height / 8) + np.floor(x * width / 8)) % 2) * 2 - 1
    rings = np.sin(np.hypot(y - 0.4, x - 0.6) * 40)
    noise = np.random.default_rng(0).standard_normal((3, height, width)) * 0.05
    r = 2 * x - 1
    g = 0.6 * checker + 0.4 * (1 - 2 * y)
    b = 0.8 * rings * (1 - y) + 0.2 * np.cos(x * 9)
    img = np.stack([r, g, b]) + noise
    return np.clip(img, -1, 1).astype(np.float32)[None]


def reference(vae: AutoencoderKLFlux2, image: np.ndarray) -> np.ndarray:
    """The pipeline's own _encode_vae_image, bound to a stub holding the VAE and _patchify_latents."""
    stub = SimpleNamespace(vae=vae, _patchify_latents=Flux2KleinPipeline._patchify_latents)
    with torch.no_grad():
        latents = Flux2KleinPipeline._encode_vae_image(stub, torch.from_numpy(image), None)
    return latents.numpy()


def check(out: Path):
    import onnxruntime as ort

    vae = load_vae()  # unmodified: default attention processor, as the pipeline runs it
    session = ort.InferenceSession(str(out / 'vae_encoder.onnx'), providers=['CPUExecutionProvider'])
    ok = True
    for h, w in CHECK_SIZES:
        image = test_image(h, w)
        ref = reference(vae, image)
        got = session.run(['latents'], {'image': image})[0]
        assert got.shape == ref.shape == (1, 128, h // 16, w // 16), (got.shape, ref.shape)
        err = float(np.abs(got - ref).max())
        scale = float(np.abs(ref).max())
        cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
        passed = err / scale < TOLERANCE
        ok &= passed
        print(f'{h}x{w}: max abs err {err:.3e}, max |ref| {scale:.3f}, ratio {err / scale:.3e}, cosine {cos:.9f}',
              'ok' if passed else 'FAIL')
        if (h, w) == (256, 384):
            np.save(out / 'check_image_256x384.npy', image)
        if (h, w) == (64, 64):
            FIXTURES.mkdir(parents=True, exist_ok=True)
            np.save(FIXTURES / 'image.npy', image)
            np.save(FIXTURES / 'latents.npy', ref.astype(np.float32))
            meta = {
                'source': f'{SOURCE}@{REVISION} vae/, diffusers Flux2KleinPipeline._encode_vae_image (argmax)',
                'generator': 'tools/export/export_flux2_vae_encoder.py test_image(64, 64)',
                'image': {'file': 'image.npy', 'dtype': 'float32', 'shape': list(image.shape), 'range': [-1, 1]},
                'latents': {'file': 'latents.npy', 'dtype': 'float32', 'shape': list(ref.shape)},
                'onnx_max_abs_err': err,
            }
            (FIXTURES / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    if not ok:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['export', 'check'])
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    export(args.out) if args.command == 'export' else check(args.out)


if __name__ == '__main__':
    main()
