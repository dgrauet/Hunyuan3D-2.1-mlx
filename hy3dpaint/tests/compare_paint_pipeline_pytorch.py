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

``--inputs`` is an ``.npz`` with ``normal_maps`` and ``position_maps``,
(N, H, W, 3) in [0, 1] with a background of ones, as the renderer makes
them. Without it, the maps of a sphere are used.

The reference attention runs on the CPU without a memory-efficient kernel:
6 views at 512 px need about 70 GB. 256 px with 6 views, or 512 px with 2,
fit in 16 GB and take about 5 minutes.

Measured with the rendered maps of case_2 passed through ``--inputs``, 15
steps: latents within 1.1% of the reference at the last step with the MLX
model in fp16 (0.5% in fp32), images within 0.25/255 on average. The
default sphere, which has nothing to do with the reference image, is a
less stable trajectory: 5% in fp16 (2% in fp32), images within 1.3/255.
The difference starts at 0.03% after the first step and grows from there;
it is the fp16 rounding of the latents, which the MLX loop keeps in fp16
whatever the model dtype.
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
    return np.stack(latents), np.stack([np.array(image) for image in images])


def run_mlx(ref, normals, positions, dino, noise, steps, dtype):
    """generate_multiview_pbr with the noise of the reference run."""
    import mlx.core as mx

    from hunyuanpaintpbr_mlx.inference import generate_multiview_pbr
    from hunyuanpaintpbr_mlx.load_model import HunyuanPaintModelMLX

    queue = [np.moveaxis(n, 1, -1) for n in noise]  # NCHW -> NHWC
    real_normal = mx.random.normal

    def normal(shape=(), dtype=mx.float32, **kwargs):
        return mx.array(queue.pop(0)).astype(dtype)

    mx.random.normal = normal
    try:
        model = HunyuanPaintModelMLX.from_pretrained()
        if dtype == "fp32":
            for module in (model.unet, model.unet_dual, model.image_proj, model.vae):
                module.set_dtype(mx.float32)
            model.learned_text_clip = {k: v.astype(mx.float32) for k, v in model.learned_text_clip.items()}

        latents = []
        scheduler_step = model.scheduler.step

        def step(*args, **kwargs):
            out = scheduler_step(*args, **kwargs)
            latents.append(np.moveaxis(np.array(out.astype(mx.float32)), -1, 1))
            return out

        model.scheduler.step = step
        out = generate_multiview_pbr(
            model,
            normal_maps=[np.asarray(image, dtype=np.float32) / 255.0 for image in normals],
            position_maps=[np.asarray(image, dtype=np.float32) / 255.0 for image in positions],
            reference_image=np.asarray(ref),
            dino_hidden_states=mx.array(dino).astype(mx.float16 if dtype == "fp16" else mx.float32),
            num_inference_steps=steps,
            guidance_scale=3.0,
            view_size=ref.width,
            seed=0,
        )
    finally:
        mx.random.normal = real_normal
    return np.stack(latents), np.stack(out["albedo"] + out["mr"])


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

    from hunyuanpaintpbr_mlx.dino_mlx import Dino_v2MLX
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
