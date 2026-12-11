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

This table is the plain SD 2.1 UNet, without the 2.5D attention paths. The
whole paint pipeline against the reference one is in
[the section on the 2.5D UNet](#the-25d-unet-against-the-reference-pipeline-fixed),
and its current numbers in [the last one](#structure-the-mlx-files-mirror-pipelinepy-and-modulespy).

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
   plain-UNet validation but re-engaged during actual inference. Done
   later: see the last section, two of them were wrong.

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

## Renderer: `MeshRenderMLX` mirrors `MeshRender` (fixed)

`mesh_render_mlx.py` had the reference's behavior on the path the pipeline
takes but not its shape: other argument orders, missing parameters and
methods, MLX-only constructor arguments and helpers. It is now a
method-by-method port: same module-level names, same methods in the same
order, same signatures (`TestMirrorsTheReference` reads both sources and
compares them).

`test_mesh_render_parity.py` runs the reference class itself, unmodified, on
the torch CPU device, with the `custom_rasterizer` extension replaced by a
stand-in built on the mlx-arsenal rasterizer, and compares every method on a
bumpy sphere (642 vertices, 1280 faces): geometry, `extract_textiles`, the
render modes and return types, `back_project` (`back_sample` and `linear`,
face and vertex shading, with and without the unreliable band), the bakes,
the texture setters and the grid-put functions. The two classes agree on
every pixel: within 2e-5 on the renders and the bakes, within one 8-bit step
on PIL outputs. It needs torch and trimesh, so it does not run in CI.

Behavior that changed:

- **Normals of small faces.** Face normals were `n / sqrt(n·n + 1e-12)`;
  the reference uses `F.normalize` (`n / max(|n|, 1e-12)`). With a cross
  product of norm 1e-6 the old normal had length 0.71. On the remeshed
  `case_2` mesh (40,000 faces) the normal was shorter than 0.999 on 8.4% of
  the faces, than 0.99 on 1.1% and than 0.9 on 0.19%. Two consequences:
  - the normal maps that condition the diffusion were wrong on 1.8% of the
    mesh pixels (98,372 of 5.5 M over the six 2048² views), with vectors as
    short as 0.30; they are unit length now, and the position maps are
    unchanged;
  - the view cosine, a plain dot product where the reference calls
    `F.cosine_similarity`, came out too low on those faces, and with it the
    `cos ** bake_exp` weight and the 75° cutoff. The effect on the bake is
    small: same painted mask, 0.001% of the texels change by more than
    1/255 on the same input views.
- **Argument order.** `render_normal`, `render_position` and `render_alpha`
  took `resolution` before `camera_distance` and `center`; a positional call
  written for the reference set the wrong parameters.
- **Return types.** `return_type` defaults to `"th"` as in the reference and
  returns an `mx.array`; `"np"` and `"pl"` are unchanged.
- **Textures.** `set_texture`, `set_texture_mr` and `set_texture_normal`
  quantize to 8 bits, resize to `texture_size` and convert to RGB unless
  `force_set=True`, as the reference does; they used to store the array as
  given. The pipeline now passes `force_set=True` for the albedo, like the
  reference pipeline.
- **`save_mesh(downsample=True)`** halves the metallic-roughness texture
  too, not only the albedo.
- **`back_project`** takes `method` and honors `bake_mode` (`"linear"` is
  ported; `"mip-map"` fails on `self.vtx_map` exactly as it does upstream).
  A view in which the mesh is not visible raises instead of returning zeros.
- **Added**: `normalize_rgb`, `bg` in `uv_feature_map`, `render_uvpos`,
  `render_sketch_from_geometry`, `convert_normal_map`, `color_rgb_to_srgb`,
  `set_texture_normal`, `set_default_texture_resolution`, `get_face_num`,
  `get_vertex_num`, `to`, the `raster_*` methods and the module-level
  grid-put functions.
- **Removed** (not in the reference): the `scale_factor`,
  `bake_angle_thres` and `boundary_scale` constructor arguments, a file path
  given to `load_mesh`, and the `_rasterize`, `_get_normals`,
  `_erode_boundary` and `_vertex_normals_from_faces` helpers (vertex shading
  now calls `trimesh.geometry.mean_vertex_normals` like the reference).

- **Bake time.** `back_project` intersected its two index lists with
  `np.intersect1d`, which hashes 10 M indices (7 s a call); the reference
  uses `torch.isin`, ported as `np.isin`. One `back_project` at 4096² goes
  from 9.4 s to 1.0 s, and a six-view bake from 58 s to 9.4 s.

The differences that remain are marked `MLX:` in the code and listed in
`docs/forward_pass.md`.

End to end on `case_2` (same mesh): Stage 2 takes 351 s (435 s before), the
two bakes accounting for the gain. The rendered views differ from the
previous run by 1.4/255 on average over the foreground, 0.7% of its pixels
by more than 20/255: the corrected normal maps change the diffusion input,
so every view is regenerated slightly differently.

## Pipeline: the MLX files mirror `textureGenPipeline.py` (fixed)

After the renderer, the files around it were ported the same way, statement
by statement: `textureGenPipeline_mlx.py`, `utils/pipeline_utils_mlx.py`,
a new `utils/multiview_utils_mlx.py` (the reference's
`multiviewDiffusionNet` wrapper, which the MLX pipeline had folded into a
private method) and `DifferentiableRenderer/mesh_utils_mlx.py`.
`test_paint_pipeline_mirrors_reference.py` parses each pair and compares
the statements; `ViewProcessorMLX` differs from `ViewProcessor` by four
lines.

Behavior that changed:

- **Guidance scale per view (bug).** The reference pipeline scales the
  guidance by `cam_mapping(azim)` only when the caller passes
  `camera_azims`, and `multiviewDiffusionNet` never does: the scale is 1
  for every view. The MLX pipeline passed the selected azimuths, so the
  views at 90°, 180° and 270° and the bottom view ran at guidance 6.0
  instead of 3.0. That is what burnt the back of the model: on `case_2`
  the back view's contrast (standard deviation of the rendered colors)
  falls from 71 to 48 with the same seed, and the dark blotches in the
  hair are gone. The front view, already at scale 1, changes through the
  multiview attention only (63 to 55).
- **Seed.** 0, as `seed_everything(0)` and the generator in the reference
  wrapper; it was 42. The two frameworks draw different noise from the same
  seed, so this only removes an arbitrary difference. The steps (15) and the
  guidance scale (3.0) are fixed in the wrapper as in the reference instead
  of being config fields.
- **Texture size on disk.** `save_mesh(downsample=True)` as in the
  reference: the 4096² atlas is written at 2048². `downsample=False` had
  been chosen to avoid color bleeding at UV island edges, which the
  reference inpainting (see above) no longer leaves room for. Rendering the
  mesh the way a glTF viewer samples it (bilinear, 1536² views), the halved
  atlas differs from the full one by 0.6/255 on average, and the exported
  JPEG by 1.8/255, with 0.13% of the pixels (4,230) off by more than
  20/255: 66 of them in flat areas, the rest on sharp detail.
- **Files.** The reference OBJ writer is used as is: `textured.obj`,
  `textured.mtl` and JPEG maps (`textured.jpg`, `textured_metallic.jpg`,
  `textured_roughness.jpg`), byte-identical to what the reference functions
  write (`test_mesh_utils_mlx.py`). The export used to go through trimesh
  (`material.mtl`, one PNG). The JPEG is within 1.3/255 of the halved atlas
  on average (41.5 dB).
- **GLB.** Built from those files, as Blender does in the reference,
  instead of from the in-memory textures. It now carries smooth vertex
  normals (`shade_type="SMOOTH"`); the previous GLB had none, which viewers
  render flat-shaded. 9.7 MB instead of 20.4 MB.
- **UV unwrapping.** Every mesh goes through xatlas, as in the reference;
  a mesh that came with UVs used to keep them.
- **Order of loading**: super-resolution, then the multiview model.
- **Removed** (not in the reference): the `use_mlx_diffusion`,
  `use_mlx_super_res`, `mlx_num_inference_steps`, `mlx_guidance_scale`,
  `mlx_seed`, `mlx_weights_source` and `mlx_super_res_filename` config
  fields (the last two are now `multiview_pretrained_path` and
  `realesrgan_ckpt_path`), the PyTorch-on-CUDA branch of the pipeline, the
  default config of `Hunyuan3DPaintPipelineMLX()` (it asked for
  `resolution=1024`), and the import fallbacks for pymeshlab and xatlas.
- `imageSuperNetMLX` takes the config, like `imageSuperNet`.

What stayed the same was checked by running the pipeline before and after
on the same views with stand-in models: the conditioning maps, the mesh
after unwrapping and both 4096² atlases are identical.

End to end on `case_2` (same mesh), Stage 2 takes 361 s (351 s before). The
rendered views differ from the previous run by 21/255 on average with the
old seed (the guidance fix alone) and by 35/255 with seed 0, which is a
different sample: the fins come out cream, as in the input image, instead
of green.

The two differences this left inside the multiview diffusion, then a
`generate_multiview_pbr` function (DINOv2 input size, VAE posterior), are
the subject of the next section.

## Conditioning: DINOv2 and VAE encoding as in the reference (fixed)

**DINOv2 input.** The reference wrapper (`Dino_v2`, called from
`multiview_utils.py`) runs the `facebook/dinov2-giant` image processor
(shortest edge to 256, 224 px center crop) and gets 257 tokens. The MLX
pipeline resized the image to 518 px, ran the model on 1,370 tokens and
pooled the patch grid to 16 × 16 afterwards. That workaround dated from a
measurement that blamed the 224 px input for a large error against
transformers. The error was in the port: `_interpolate_pos_embed` resized
the position embeddings with `antialias=True`, which transformers does not
(`Dinov2Embeddings.interpolate_pos_encoding`: bicubic, `align_corners=False`).

Against `Dinov2Model` (float32) on the `case_2` image, mean relative error of
the tokens fed to the UNet:

| MLX tokens | error |
|---|---|
| 518 px, pooled to 16 × 16 (before) | 79% (cosine 0.65 per token) |
| 224 px, antialiased position embeddings | 11% |
| 224 px, reference interpolation, float32 | 0.07% |
| 224 px, reference interpolation, fp16 (what runs) | 0.21% |

`dino_mlx.py` now has the interpolation in numpy (it called torch, which
users do not have), `dino_processor` (the `BitImageProcessor` steps, equal
to transformers' PIL-backed processor to 1e-6) and `Dino_v2MLX`, the port of
the wrapper. As in the reference, `multiviewDiffusionNetMLX` owns it, loads
it from `config.dino_ckpt_path` and passes `dino_hidden_states` to the
generation.

**DINO states of the uncond and ref batches.** The reference zeroes the DINO
states of the first two batches of the guidance triple *before* the
projection (`pipeline.py:307-312`, `modules.py:1006`), so these batches run
`attn_dino` over `ImageProjModel(0)`. That is four distinct tokens repeated
257 times, with an RMS of 0.53, against 0.73 for the projection of the real
tokens: the projection has a bias and a LayerNorm. The MLX loop skipped
`attn_dino` in those two passes. They now receive the projected zeros.

**VAE encoding.** `encode_images` is the reference method: the latents are
`posterior.sample() * scaling_factor`. The port took the posterior mean. On
`case_2` the posterior standard deviation is 1.7e-4 on average (4.1e-3 at
most) for latents whose standard deviation is 6.3, so this changes little.
`AutoencoderKLMLX.encode` and `decode` now follow diffusers (a posterior
object, no `scaling_factor` inside). Two things came with it:

- The VAE GroupNorms used MLX's default `eps=1e-5`; diffusers builds them
  with 1e-6. Not measurable with the real weights (the fp16 storage of the
  weights dominates: 1.7e-3 mean difference on the latent means against the
  reference VAE in float32, with either value), visible with random ones.
- `convert_vae_weights_to_mlx` transposed Linear weights. Only tests use
  it; the shipped weights are right (checked against the reference file).

**Random streams.** The reference draws the initial latents from a
generator seeded with 0 and the posterior samples from the global stream,
seeded with 0 by `seed_everything`. Same here: the latents come from
`mx.random.key(seed)`, the posterior samples from the global stream in the
reference order (reference image, normal maps, position maps). The initial
noise of seed 0 is therefore not the one of the previous commit.

**Effect** on `case_2`, same mesh, Stage 2 end to end:

| | rendered views vs before | Stage 2 |
|---|---|---|
| before | | 346 s |
| after, with the previous initial noise | 31/255 mean, 58% of pixels > 20/255 | 358 s |
| after, as shipped | 46/255 mean, 70% of pixels > 20/255 | 357 s |

With the noise held, the generated albedo views lose contrast (standard
deviation per view 31, 28, 31, 26, 18, 25 before; 27, 21, 24, 22, 15, 20
after) and move toward the input image: the tail goes from a saturated navy
to separate iridescent scales, the hair from blue to silver, the top from
white to blue. The underside of the tail picks up an olive tint that the
input image does not show from the front. `smeltr`: same kernels as the
previous recording, all fp16 on the hot path; the fp32 copy that the token
pooling issued 680 times is gone.

Not compared with the PyTorch pipeline end to end at that point; the next
section does it, and fixes the two differences noted then (truncated
output quantization, float32 voxel indices).

## The 2.5D UNet against the reference pipeline (fixed)

Until here, only the plain SD 2.1 UNet, the VAE, the scheduler and DINOv2
had been compared with PyTorch. The reference `UNet2p5DConditionModel` and
`HunyuanPaintPipeline` now run next to the MLX code
(`tests/compare_paint_pipeline_pytorch.py`: CPU, float32, weights rounded
to fp16, same initial latents and posterior noise on both sides). The MLX
loop was far from the reference; two defects account for it.

**Reference attention.** `RefAttnProcessor2_0` computes one attention for
both materials: the values `[to_v(ref), to_v_mr(ref)]` are concatenated on
the channel axis, reshaped to `(heads, 2 * head_dim)`, and the output is
split in two halves that go to `to_out` and `to_out_mr`. The reshape does
not keep the materials apart: head `h` gets the chunks `2h` and `2h + 1` of
the concatenation. With the 5 heads of the first level, `to_out` receives
the albedo values of heads 0, 2, 4 and the mr values of heads 1, 3. The MLX
block ran one clean attention per material, with the same weights. This is
the path that carries the appearance of the input image.

**Voxel indices of the multiview RoPE.** `compute_discrete_voxel_indice`
begins with `position = position.half()`. The pipeline passes an fp16
tensor, so this is the tensor itself, and the masked assignment that
follows zeroes the background in the caller's maps. The first of the four
resolutions is computed as written; the three coarser ones find zeros where
the background was, count them as valid, and average them into the cells of
the silhouette. The MLX port computed every level from clean maps, in
float32. On the `case_2` position maps (512 px, 6 views), share of the
tokens that carry a position and get another index:

| grid | voxels | differ | by more than 1 |
|---|---|---|---|
| 64 | 512 | 22% | 0 |
| 32 | 256 | 46% | 40% (up to 225) |
| 16 | 128 | 67% | 58% |
| 8 | 64 | 94% | 77% |

The first line is the fp16 arithmetic alone, the others the background.
The port now does what the reference does, in numpy: IEEE half
arithmetic, the cell sums accumulated in float32 and rounded to fp16
(`sum_functor<Half, float>` on CUDA, same result on CPU; MLX accumulates
half sums in half and is off by up to 2.6 over a 4,096 pixel cell), and
the in-place edit. The indices are equal to torch's, entry for entry.

Also fixed: the GroupNorm of `Transformer2DModel` used eps 1e-5 where
diffusers builds it with 1e-6 (the resnets do use 1e-5); the decoded
images were truncated to 8 bits, in fp16, where the reference converts to
float32 and rounds; `cam_mapping` wrapped the azimuth, which the reference
does not (no effect: the wrapper passes no azimuths).

**One UNet forward** (the three guidance batches, 2 views, 16 x 16
latents, real weights, MLX in float32), relative error of the noise
prediction against the reference:

| | uncond | ref | full | guided |
|---|---|---|---|---|
| before | 9.4% | 32% | 33% | 81% |
| reference voxel indices | 0.002% | 32% | 33% | 81% |
| + reference attention layout | 0.002% | 0.002% | 0.003% | 0.006% |
| + GroupNorm eps | 0.0002% | 0.0003% | 0.0003% | 0.001% |

**The whole pipeline**, 15 steps on the `case_2` inputs, against the
reference images (0 to 255):

| | latents, last step | images, mean | pixels off by > 20 |
|---|---|---|---|
| 256 px, 6 views: before (fp16) | 53% | 16.6 | 54% |
| 256 px, 6 views: after, fp16 (what runs) | 1.1% | 0.23 | 0.04% |
| 256 px, 6 views: after, float32 | 0.5% | 0.05 | 0.00% |
| 512 px, 2 views: before (fp16) | 62% | 11.4 | 19% |
| 512 px, 2 views: after, fp16 | 0.9% | 0.23 | 0.04% |
| 512 px, 2 views: after, float32 | 0.3% | 0.05 | 0.00% |

Before, the albedo was washed out (the blue of the hair and of the tail
mostly gone) and the metallic-roughness views had a green cast on their
background and stray yellow and red areas. 6 views at 512 px did not fit on
the CPU with torch at the time (the multiview attention has 24,576 tokens),
hence the two smaller configurations, which cover the 6-view batch and the
512 px resolutions separately. The script has since learned to run the full
size; its numbers are in
[the last section](#structure-the-mlx-files-mirror-pipelinepy-and-modulespy).

The remaining difference is rounding, amplified step after step: it is
0.03% after the first step. In the float32 rows the MLX latents are still
fp16 (the loop keeps them so); with float32 latents the first step is at
0.008%. How fast it grows depends on the inputs: on the maps of a sphere
with the same reference image, which is the default of the script, the
last step is at 5% in fp16 and 2% in float32, and the images at 1.3/255.

What the comparison does not cover: the reference ran in float32 on the
CPU, not in fp16 on CUDA. The fp16 arithmetic of the voxel indices is
reproduced exactly; the rest of the fp16 behaviour is MLX's.

**Full size** (512 px, 6 views, `case_2`, same mesh and same noise as the
previous section's last run): the generated albedo views move by 9.3/255 on
average (16% of the pixels by more than 20/255), the metallic-roughness
views by 6.2/255, the rendered views of the textured mesh by 40/255 (71% of
the foreground pixels by more than 20/255). The tail is now the blue,
iridescent one of the input image instead of grey scales, the cheeks and
the jewellery have their colors, and the olive tint under the tail is gone.
Stage 2 takes 358 s (357 s before). `smeltr`: the same float32 kernels as
the previous recording, with the same dispatch counts; the hot path is
fp16.

What was left as it was, the layout of the code, is the subject of the
next section.

## Structure: the MLX files mirror `pipeline.py` and `modules.py`

The previous sections made the paint code compute what the reference
computes. It was still laid out its own way: a `generate_multiview_pbr`
function, a `load_model.py`, the 2.5D attention paths written inline in the
transformer block, three sequential guidance passes. It now has the
reference's classes, methods and signatures, file for file:

| reference | MLX |
|---|---|
| `hunyuanpaintpbr/pipeline.py`: `HunyuanPaintPipeline` | `hunyuanpaintpbr_mlx/pipeline_mlx.py`: `HunyuanPaintPipelineMLX` |
| `hunyuanpaintpbr/unet/modules.py`: `UNet2p5DConditionModel`, `Basic2p5DTransformerBlock`, `ImageProjModel`, `Dino_v2`, voxel indices | `hunyuanpaintpbr_mlx/unet/modules_mlx.py` |
| `hunyuanpaintpbr/unet/attn_processor.py`: `SelfAttnProcessor2_0`, `RefAttnProcessor2_0`, `PoseRoPEAttnProcessor2_0` | `hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py` |
| diffusers: `StableDiffusionPipeline`, `VaeImageProcessor`, `retrieve_timesteps` | `hunyuanpaintpbr_mlx/diffusers_mlx.py`, what the pipeline uses of them |
| diffusers: `UNet2DConditionModel`, `Attention`, `BasicTransformerBlock` | `hunyuanpaintpbr_mlx/unet/unet_mlx.py`, `blocks_mlx.py` |

`UNet2p5DConditionModelMLX` wraps a plain UNet as the reference does:
`init_attention` replaces each transformer block by a
`Basic2p5DTransformerBlock` that holds the original one, `unet_dual` is a
copy of the plain UNet, and the conditions travel through
`cross_attention_kwargs`. In `utils/multiview_utils_mlx.py`, `forward_one`
is the reference's but for the generator (a PRNG key) and the class name it
checks.
`test_paint_pipeline_mirrors_reference.py` parses both sides and compares
the classes, their methods in order and their signatures, and the source of
the methods that have no tensor code.

What this changed in what runs:

- **One batch of three.** The three guidance predictions come from one UNet
  call on `[uncond, ref, full]` (36 samples at 6 views) instead of three
  calls of 12. "No reference" is `ref_scale = 0` on the output of the
  reference attention, as in the reference, not a skipped attention.
- **Rotary embeddings computed once.** The reference keeps them in the
  cache of the call; the previous code recomputed them at every attention.
- **Latents in the model dtype.** The loop kept them in fp16 even with a
  float32 model, which is where the residual difference of the float32 rows
  of the previous section came from.
- **Strict weight loading.** The converted checkpoint names the parameters
  of the wrapped block without its `transformer.` level and the output
  projections without their index; `from_pretrained` renames the 1,747 keys
  and loads with `strict=True`.

Documented deviation: the reference decodes the 12 views in one VAE call.
At 512 px that is a 24 GB peak of unified memory, against 9 GB for the
denoising loop. `AutoencoderKLMLX` has diffusers' `enable_slicing`, and the
MLX wrapper turns it on: one view at a time, same images.

**Against the reference** (`compare_paint_pipeline_pytorch.py`, 15 steps,
same noise), latents at the last step and images (0 to 255):

| | fp16 (what runs) | float32 |
|---|---|---|
| `case_2` maps, 256 px, 6 views | 1.2%, 0.24 | 0.002%, 0.001 |
| `case_2` maps, 512 px, 2 views | 1.7%, 0.26 | 0.002%, 0.003 |
| `case_2` maps, 512 px, 6 views (full size) | 0.76%, 0.12 | not run |
| sphere (script default), 256 px, 6 views | 5.1%, 1.2 | 0.006%, 0.002 |

In float32 the port is the reference to float precision, over the whole
trajectory. The fp16 rows are rounding: 0.03% after the first step,
amplified from there, and of the same size as before the change (1.1% and
0.23 on the first row).

The full-size row came later. In one call, the multiview attention of a
512 px, 6-view run holds 72 GB of scores on the CPU. The script now
computes the reference attention by blocks of query rows
(`attention_by_blocks`, 1.5 GB of scores at a time), which leaves its output
as it was (`test_compare_paint_pipeline_pytorch.py`), and decodes one view
at a time on both sides. The reference then takes 30 minutes and the run
fits on a 32 GB machine (20 GB resident at most). No pixel of the 12 views
is off by more than 20/255. Run again with the blocks, the first row is at
1.0% and 0.22: the same rounding, amplified along a slightly different
path.

A second full-size input, `assets/example_images/1037.png` (a revolver) on
its Stage 1 mesh, is at 0.42% and 0.05/255. Its cylinder and trigger, black
in the input image, come out as blue as the frame in the albedo. That is
the model: the reference pipeline paints them the same.

**Against the previous code** (512 px, 6 views, `case_2`, same mesh, same
noise): the generated views differ by 0.10/255 (albedo) and 0.03/255
(metallic-roughness) on average, the rendered views of the textured mesh by
1.1/255 (0.06% of the foreground pixels by more than 20/255). A batch of
three does not round like three batches of one. Stage 2 takes 354 s (358 s
before); a denoising step takes about 17 s either way. `smeltr`: the hot
path is fp16 (`steel_attention_float16`, fp16 GEMMs and convolutions); the
kernels with float32 operands go from an estimated 45 s of GPU time to 11 s,
mostly the rotary embeddings that are no longer recomputed. What remains in
float32 in the UNet is the reference's own island: the rotation of the
queries and keys (`x.float() * cos + x_rotated.float() * sin`, cast back).
