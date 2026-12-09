# MLX vs PyTorch Numerical Validation - RESOLVED

## Current state

| Component | Diff (max_abs) | Status |
|---|---|---|
| VAE encode | 0 px round-trip shift | ✅ MATCH (weights bit-identical; forward needed the encoder downsample padding fix below) |
| Conv layers | 0 | ✅ MATCH |
| GroupNorm | 7e-7 | ✅ MATCH (with pytorch_compatible=True) |
| Timestep embedding | 3e-5 | ✅ MATCH |
| ResNet block | 1e-5 | ✅ MATCH |
| Self-attention (attn0) | 6.8e-5 | ✅ MATCH |
| down_block_0 full | 1.6e-4 | ✅ MATCH |
| mid_block | 3.6e-4 | ✅ MATCH |
| up_block_0 | 1.7e-4 | ✅ MATCH |
| **Full UNet final** | **1.17e-5** | **✅ MATCH** |

## Root cause (identified and fixed)

**Diffusers `attention_head_dim` config is a misnomer — it specifies `num_heads`, not per-head dim.**

For SD 2.1 paint UNet, `attention_head_dim=[5, 10, 20, 20]` with
`block_out_channels=[320, 640, 1280, 1280]` means:
- 5 heads × 64 dim (block 0)
- 10 heads × 64 dim (block 1)
- 20 heads × 64 dim (blocks 2–3)

The MLX port originally interpreted the values as per-head dim and computed
`num_heads = channels // head_dim`, giving 64 heads × 5 dim per block —
the *opposite* of what diffusers does.

Because `inner_dim = num_heads × head_dim = channels` either way, weight
tensors load at the correct shape. The bug only manifests at runtime when
Q/K/V are reshaped for multi-head attention: `softmax(QK^T/√d)` operates
on a completely different grouping, producing numerically different outputs.

### Symptom chain
1. Single attention layer diverges by ~0.5 max_abs
2. ResNet after attn inherits the error, amplifies it (0.56)
3. Full UNet: 0.21 max_abs, ~3% relative norm error per pass
4. 15 denoising steps × CFG cumulative divergence → latents drift toward a
   neutral value
5. VAE decodes neutral latent to cyan/white blobs instead of textures

## Fix

Three one-line changes in `hunyuanpaintpbr_mlx/unet/unet_mlx.py`:

- Down blocks: `num_heads = self._attention_head_dims[i]`
  (was `ch // self._attention_head_dims[i]`)
- Mid block: `num_mid_heads = self._attention_head_dims[-1]`
  (was `mid_channels // self._attention_head_dims[-1]`)
- Up blocks: `num_heads = self._attention_head_dims[rev_idx]`
  (was `ch // self._attention_head_dims[rev_idx]`)

## Validation

```bash
cd /Users/dgrauet/Work/Hunyuan3D-2.1-mlx/hy3dpaint
python3 tests/compare_mlx_pytorch.py
```

Final line should show `[final] max_abs=1.17e-05 [MATCH]`. All six layers
(conv_in, down_block_0, mid_block, up_block_0, conv_out, final) match.

## Next steps

1. Run end-to-end paint inference with the real mermaid mesh + astronaut
   texture and confirm textures are now coherent (not cyan/white).
2. If textures appear but quality lags, investigate remaining 2.5D paths
   (MDA, reference, multiview, DINO) — these were disabled in the above
   plain-UNet validation but re-engaged during actual inference.

## VAE encoder downsample padding (fixed)

The "VAE encode" row above originally only covered the weights. The forward
pass was not compared and was wrong: the encoder `Downsample2D` used a
symmetric `padding=1`, while diffusers builds it with `padding=0` and pads
bottom/right only (`F.pad(x, (0, 1, 0, 1))`). Output shapes are identical, so
nothing failed, but every stage read its window one pixel early.

Symptom: latents encoded 1 + 2 + 4 = 7 px down-right of the input. The UNet
is conditioned on the encoded normal/position maps, so it painted every view
7 px (at 512) off the mesh silhouette, and the bake smeared background grey
and neighbouring colours along every edge.

Check: encode then decode any image and measure the translation
(`cv2.phaseCorrelate`). Before: (7.1, 7.1) px. After: (0.0, 0.0) px.

## Paint sampler: UniPC, not DDIM (fixed)

The reference does not sample with the scheduler stored in the checkpoint.
`utils/multiview_utils.py` replaces that DDIM scheduler with
`UniPCMultistepScheduler.from_config(config, timestep_spacing="trailing")`
and runs 15 steps: a second-order multistep predictor (`bh2`, data
prediction) with a corrector, falling back to first order on the last step.

`UniPCMultistepSchedulerMLX` carried the name but took a single first-order
DDIM step per call, with no history and no corrector. The timesteps were the
same, so nothing looked wrong; only the integration error was larger.
`scheduler_mlx.py` is now a method-by-method port of the diffusers class.

Check (`test_matches_diffusers_unipc`): same model outputs through both
schedulers, compared after every step. fp32: max abs diff 2e-6. fp16: one
unit in the last place, and the samples stay fp16 like the reference (its
fp32 0-d schedule tensors are weak in PyTorch promotion; the port passes
them as Python floats).

Size of the old error, on an exact nonlinear denoiser (data = ±1,
`E[x0 | x_t] = tanh(alpha x / sigma^2)`), mean abs distance to a 1000-step
solution after 15 steps: 0.0072 with the old step, 0.0032 with UniPC.

On a full Stage 2 run (same mesh, image and seed) the views keep their
subject and layout, and local contrast rises: mean absolute Laplacian over
the foreground goes up in 5 of 6 albedo views and in all 6
metallic-roughness views (+12% to +55% on the latter). Diffusion time is
unchanged (260 s for 15 steps).

The change is not only sharpness. On `assets/case_2` the back view
(azimuth 180) comes out with much darker hair than before (mean abs
difference 31.6/255 on that view, 11 to 20 on the others). To tell which of
the two 15-step results is right, both samplers were also run for 50 steps.
Mean abs difference over the foreground, averaged over the 6 albedo views
(/255):

| 15-step result | vs old step, 50 steps | vs UniPC, 50 steps |
|---|---|---|
| old step | 15.4 | 16.9 |
| UniPC | 12.4 | 11.9 |

The two 50-step runs agree with each other (2.6) and both show the darker
back hair, so that shading is what the model produces at convergence; the
old step's lighter result was integration error. UniPC at 15 steps is the
closer of the two on every view, though it overshoots: its back view is
darker than either 50-step result. The metallic-roughness views follow the
same order with a smaller gap (17.7 and 18.2 for UniPC against 19.4 and
20.2).

## UV inpainting: the reference recipe (fixed)

The reference `uv_inpaint` does two things: `meshVerticeInpaint` (C++,
`mesh_inpaint_processor.cpp`) propagates colors along the mesh edges and
stamps one texel per face corner, then `cv2.inpaint(..., 3, cv2.INPAINT_NS)`
fills every remaining texel.

The MLX `uv_inpaint` had drifted into a different algorithm: vertex seeds
averaged over UV islands instead of last write wins, whole faces filled with
barycentric vertex colors plus a 4 px conservative margin, and a nearest
painted texel (EDT) pass that replaced the Navier-Stokes result on every
unpainted texel. It also took `self.vtx_pos` directly instead of `get_mesh()`
and had `method` and `vertex_inpaint` in the opposite order.

`mesh_inpaint_py.py` is now a function-by-function port of the C++ file
(`smooth`, `forward` and `meshVerticeColor`), and `uv_inpaint` mirrors the
reference method.

Check against the extension built with `compile_mesh_painter.sh`
(`test_matches_the_reference_extension`, skipped when it is not built), and
on a real bake (27k vertices, 40k faces, 4096² atlas, 47% painted): identical
masks, 9420 stamped texels, stamped colors within 2.2e-6 (the port
accumulates in double, the C++ in float), and a byte-identical uint8 texture
after `cv2.inpaint`. The port takes 0.9 s where the C++ takes 0.08 s.


## UV atlas rasterization: one pass, on the reference texel grid (fixed)

The reference rasterizes the UV atlas in one call
(`raster_rasterize(vtx_uv, self.uv_idx, resolution=self.texture_size)`), which
maps texel `(row, col)` to `uv = (col / (W - 1), row / (H - 1))`.

`extract_textiles` instead split atlases of 4096² and more (the default
`texture_size`) into 4 × 4 tiles, added when a single dispatch of the old
rasterizer exceeded the Metal command-buffer budget. Each tile was rasterized
on its own `(W/4 - 1)` grid, so inside a tile the sampled uv drifted from the
reference by up to 0.75 texel, with the same uv sampled twice across every
tile seam. On a real mesh (27k vertices, 40k faces, 4096² atlas) 529,066
texels (5% of the covered ones) got a different face than in one pass, and
48k texels on island borders flipped between covered and empty in each
direction.

The tile-binned rasterizer of mlx-arsenal 0.19 takes 26 ms for that atlas in
one pass (82 ms at 8192²), so the tiling is gone. Two more reference
mismatches in the same code went with it:

- the atlas was rasterized with `pos_idx` instead of `uv_idx` (no effect in
  the pipeline, where `load_mesh` sets them equal as the reference does, but
  wrong for a mesh with split UV islands);
- `fast_bake_texture` had two extra merge modes (`face_wta`, `wta`) that the
  reference does not have and nothing used.

End to end on `case_2` (same mesh, six views rendered from the textured
result): the views differ from the tiled run by 1.0/255 on average over the
foreground, 0.7% of its pixels by more than 20/255; Stage 2 takes 435 s
(432 s before).
