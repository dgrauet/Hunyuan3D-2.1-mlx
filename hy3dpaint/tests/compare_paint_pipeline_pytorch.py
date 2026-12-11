"""Run the reference HunyuanPaintPipeline and the MLX one on the same inputs.

The reference runs in PyTorch on the CPU, in float32, with its weights
rounded to fp16 (what the MLX checkpoint stores). Both sides get the same
initial latents and the same VAE posterior noise, so the denoising
trajectories can be compared step by step, and the decoded images at the
end.

Manual script, not collected by pytest: it needs the reference weights
(``tencent/Hunyuan3D-2.1``, about 4 GB for the paint UNet and VAE), the MLX
weights, and torch, diffusers, transformers and einops.

Usage:
    cd hy3dpaint
    python tests/compare_paint_pipeline_pytorch.py                # 256 px, 6 views
    python tests/compare_paint_pipeline_pytorch.py --view-size 512 --views 2
    python tests/compare_paint_pipeline_pytorch.py --inputs maps.npz
    python tests/compare_paint_pipeline_pytorch.py --inputs maps.npz --view-size 512   # full size

``--inputs`` is an ``.npz`` with ``normal_maps`` and ``position_maps``,
(N, H, W, 3) in [0, 1] with a background of ones, as the renderer makes
them. Without it, the maps of a sphere are used.

The reference attention runs on the CPU, by blocks of query rows
(``attention_by_blocks``): in one call, the multiview attention of 6 views
at 512 px would hold 72 GB of scores. 256 px with 6 views, or 512 px with 2,
take about 6 minutes. The full size, 512 px with 6 views, takes 35 and fits
on a 32 GB machine.

Measured with the rendered maps of case_2 passed through ``--inputs``, 15
steps. With ``--mlx-dtype fp32`` the two pipelines agree to float32
precision: latents within 0.002% of the reference at the last step, images
within 0.001/255 on average. In fp16, which is what runs, the latents are
within 1.2% and the images within 0.25/255 (0.8% and 0.12/255 at full
size). The default sphere, which has nothing to do with the reference
image, is a less stable trajectory: 5% in fp16 (0.006% in fp32), images
within 1.2/255. The fp16 difference is rounding, amplified step after step:
it is 0.03% after the first step.
"""

import argparse
import os
import sys
import time
import types

import numpy as np
from PIL import Image

HY3DPAINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, HY3DPAINT)

# Bytes of attention scores the reference computes at once.
ATTENTION_BLOCK_BYTES = 3 * 2**29


def attention_by_blocks(scaled_dot_product_attention, block_bytes=ATTENTION_BLOCK_BYTES):
    """``scaled_dot_product_attention`` computed by blocks of query rows.

    The rows of an attention do not depend on each other, so the output is
    that of the single call. The scores of the multiview attention of a
    512 px, 6-view run (24,576 tokens, 72 GB for the guidance batch) are
    never held whole.
    """
    import torch

    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        # Scores of one query row of one sample, all heads.
        row = int(np.prod(query.shape[1:-2])) * key.shape[-2] * query.element_size()
        if query.shape[0] * query.shape[-2] * row <= block_bytes or attn_mask is not None or is_causal:
            return scaled_dot_product_attention(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs
            )
        rows = max(1, block_bytes // row)
        out = torch.empty(*query.shape[:-1], value.shape[-1], dtype=value.dtype)
        for b in range(query.shape[0]):
            for start in range(0, query.shape[-2], rows):
                out[b, ..., start : start + rows, :] = scaled_dot_product_attention(
                    query[b : b + 1, ..., start : start + rows, :],
                    key[b : b + 1],
                    value[b : b + 1],
                    dropout_p=dropout_p,
                    **kwargs,
                )[0]
        return out

    return attention


def sphere_maps(n_views, size):
    """Normal and position maps of a sphere seen from n_views azimuths."""
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx - size / 2 + 0.5) / (size * 0.4)
    y = -(yy - size / 2 + 0.5) / (size * 0.4)
    inside = x**2 + y**2 < 1
    z = np.sqrt(np.clip(1 - x**2 - y**2, 0, 1))
    normals, positions = [], []
    for v in range(n_views):
        a = 2 * np.pi * v / n_views
        world = np.stack([x * np.cos(a) + z * np.sin(a), y, -x * np.sin(a) + z * np.cos(a)], axis=-1)
        normal = world * 0.5 + 0.5
        position = world * 0.4 + 0.5
        normal[~inside] = 1.0
        position[~inside] = 1.0
        normals.append(np.round(normal * 255) / 255)
        positions.append(np.round(position * 255) / 255)
    return np.stack(normals).astype(np.float32), np.stack(positions).astype(np.float32)


def run_reference(pt_root, ref, normals, positions, dino, noise, steps):
    """The reference pipeline. Returns (latents after each step, images)."""
    import torch

    # Import the reference modules without the package __init__, which
    # pulls the training code (pytorch_lightning).
    for name, sub in (("hunyuanpaintpbr", ""), ("hunyuanpaintpbr.unet", "unet")):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(HY3DPAINT, "hunyuanpaintpbr", sub)]
        sys.modules[name] = package
    # The reference moves tensors to "cuda" by name in two places.
    tensor_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        args = tuple(a for a in args if not (isinstance(a, str) and a.startswith("cuda")))
        return tensor_to(self, *args, **kwargs) if args or kwargs else self

    torch.Tensor.to = to
    scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
    torch.nn.functional.scaled_dot_product_attention = attention_by_blocks(scaled_dot_product_attention)

    from diffusers import AutoencoderKL, DDIMScheduler, UniPCMultistepScheduler
    from diffusers.models.autoencoders import vae as vae_module
    from hunyuanpaintpbr.pipeline import HunyuanPaintPipeline
    from hunyuanpaintpbr.unet.modules import UNet2p5DConditionModel

    posterior_noise = [torch.from_numpy(n.astype(np.float32)) for n in noise[:3]]

    def sample(self, generator=None):
        return self.mean + self.std * posterior_noise.pop(0)

    vae_module.DiagonalGaussianDistribution.sample = sample

    unet = UNet2p5DConditionModel.from_pretrained(os.path.join(pt_root, "unet")).eval().half().float()
    vae = AutoencoderKL.from_pretrained(os.path.join(pt_root, "vae")).eval().half().float()
    scheduler = UniPCMultistepScheduler.from_config(
        DDIMScheduler.from_pretrained(os.path.join(pt_root, "scheduler")).config, timestep_spacing="trailing"
    )
    pipeline = HunyuanPaintPipeline(vae, None, None, unet, scheduler, None)
    pipeline.set_progress_bar_config(disable=True)
    pipeline.eval()
    # One view decoded at a time, on both sides: same images, less memory.
    pipeline.vae.enable_slicing()

    latents = []

    def on_step_end(pipe, i, t, callback_kwargs):
        latents.append(callback_kwargs["latents"].numpy().copy())
        print(f"    reference step {i} (t={int(t)})", flush=True)
        return {}

    with torch.no_grad():
        images = pipeline(
            [ref],
            num_inference_steps=steps,
            prompt=None,
            sync_condition=None,
            guidance_scale=3.0,
            width=ref.width,
            height=ref.height,
            num_in_batch=len(normals),
            images_normal=[normals],
            images_position=[positions],
            dino_hidden_states=torch.from_numpy(dino),
            latents=torch.from_numpy(noise[3].astype(np.float32)),
            callback_on_step_end=on_step_end,
        ).images
    torch.Tensor.to = tensor_to
    torch.nn.functional.scaled_dot_product_attention = scaled_dot_product_attention
    return np.stack(latents), np.stack([np.array(image) for image in images])


def run_mlx(ref, normals, positions, dino, noise, steps, dtype):
    """The MLX pipeline, with the noise of the reference run."""
    import mlx.core as mx

    from hunyuanpaintpbr_mlx import vae_mlx
    from hunyuanpaintpbr_mlx.pipeline_mlx import HunyuanPaintPipelineMLX
    from hunyuanpaintpbr_mlx.scheduler_mlx import UniPCMultistepSchedulerMLX

    dtype = mx.float16 if dtype == "fp16" else mx.float32
    to_mlx = lambda n: mx.array(np.moveaxis(n, 1, -1)).astype(dtype)  # NCHW -> NHWC  # noqa: E731
    posterior_noise = [to_mlx(n) for n in noise[:3]]
    posterior_sample = vae_mlx.DiagonalGaussianDistribution.sample

    def sample(self, generator=None):
        return self.mean + self.std * posterior_noise.pop(0)

    vae_mlx.DiagonalGaussianDistribution.sample = sample
    try:
        pipeline = HunyuanPaintPipelineMLX.from_pretrained("dgrauet/hunyuan3d-2.1-mlx", dtype=dtype)
        pipeline.scheduler = UniPCMultistepSchedulerMLX.from_config(
            pipeline.scheduler.config, timestep_spacing="trailing"
        )
        pipeline.set_progress_bar_config(disable=True)
        pipeline.eval()
        pipeline.vae.enable_slicing()

        latents = []

        def on_step_end(pipe, i, t, callback_kwargs):
            latents.append(np.moveaxis(np.array(callback_kwargs["latents"].astype(mx.float32)), -1, 1))
            return {}

        images = pipeline(
            [ref],
            num_inference_steps=steps,
            prompt=None,
            sync_condition=None,
            guidance_scale=3.0,
            width=ref.width,
            height=ref.height,
            num_in_batch=len(normals),
            images_normal=[normals],
            images_position=[positions],
            dino_hidden_states=mx.array(dino).astype(dtype),
            latents=to_mlx(noise[3]),
            callback_on_step_end=on_step_end,
        ).images
    finally:
        vae_mlx.DiagonalGaussianDistribution.sample = posterior_sample
    return np.stack(latents), np.stack([np.array(image) for image in images])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--image", default=os.path.join(HY3DPAINT, "assets", "case_2", "image.png"))
    parser.add_argument("--inputs", help=".npz with normal_maps and position_maps, (N, H, W, 3) in [0, 1]")
    parser.add_argument("--view-size", type=int, default=256)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--mlx-dtype", choices=["fp16", "fp32"], default="fp16")
    parser.add_argument("--pt-root", help="hunyuan3d-paintpbr-v2-1 directory of the reference weights")
    parser.add_argument("--output", help="directory to save the images of both sides to")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    pt_root = args.pt_root or os.path.join(
        snapshot_download(
            "tencent/Hunyuan3D-2.1",
            allow_patterns=[f"hunyuan3d-paintpbr-v2-1/{part}/*" for part in ("unet", "vae", "scheduler")],
        ),
        "hunyuan3d-paintpbr-v2-1",
    )

    V, N = args.view_size, args.views
    if args.inputs:
        maps = np.load(args.inputs)
        normal_maps, position_maps = maps["normal_maps"][:N], maps["position_maps"][:N]
        N = len(normal_maps)
    else:
        normal_maps, position_maps = sphere_maps(N, V)
    to_pil = lambda a: Image.fromarray(np.round(a * 255).astype(np.uint8)).resize((V, V))  # noqa: E731
    normals = [to_pil(a) for a in normal_maps]
    positions = [to_pil(a) for a in position_maps]

    # The reference image, on a white background and at the view size, as
    # the wrapper passes it.
    image = Image.open(args.image)
    if image.mode == "RGBA":
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image)
    ref = image.convert("RGB").resize((V, V))

    import mlx.core as mx

    from hunyuanpaintpbr_mlx.unet.modules_mlx import Dino_v2MLX
    from utils.image_super_utils_mlx import resolve_ckpt_path

    weights = types.SimpleNamespace(multiview_pretrained_path="dgrauet/hunyuan3d-2.1-mlx")
    dino_v2 = Dino_v2MLX(resolve_ckpt_path("paint_dino.safetensors", weights))
    dino = np.array(dino_v2(ref).astype(mx.float32))
    del dino_v2

    h = V // 8
    rng = np.random.RandomState(0)
    # Posterior noise of the reference image, the normal maps and the
    # position maps, then the initial latents; fp16 values on both sides.
    noise = [rng.randn(*s).astype(np.float16) for s in ((1, 4, h, h), (N, 4, h, h), (N, 4, h, h), (2 * N, 4, h, h))]

    t = time.time()
    print(f"Reference pipeline ({V} px, {N} views, {args.steps} steps, CPU)...", flush=True)
    pt_latents, pt_images = run_reference(pt_root, ref, normals, positions, dino, noise, args.steps)
    print(f"  done in {time.time() - t:.0f}s")
    t = time.time()
    print(f"MLX pipeline ({args.mlx_dtype})...", flush=True)
    mlx_latents, mlx_images = run_mlx(ref, normals, positions, dino, noise, args.steps, args.mlx_dtype)
    print(f"  done in {time.time() - t:.0f}s")

    print("\nstep | latents: relative error | max abs")
    for i in range(len(pt_latents)):
        d = mlx_latents[i] - pt_latents[i]
        rel = np.sqrt((d**2).mean()) / np.sqrt((pt_latents[i] ** 2).mean())
        print(f"  {i:2d}   {rel:.3e}   {np.abs(d).max():.3e}")
    d = np.abs(mlx_images.astype(np.int16) - pt_images.astype(np.int16))
    print(
        f"\nimages: mean abs difference {d.mean():.3f}/255 (albedo {d[:N].mean():.3f}, mr {d[N:].mean():.3f}), "
        f"pixels off by more than 20/255: {(d.max(-1) > 20).mean() * 100:.2f}%"
    )

    if args.output:
        os.makedirs(args.output, exist_ok=True)
        for side, images in (("pytorch", pt_images), ("mlx", mlx_images)):
            for i, im in enumerate(images):
                kind = "albedo" if i < N else "mr"
                Image.fromarray(im).save(os.path.join(args.output, f"{side}_{kind}_{i % N}.png"))
        print(f"images saved to {args.output}")


if __name__ == "__main__":
    main()
