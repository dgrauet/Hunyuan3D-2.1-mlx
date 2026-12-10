# Hunyuan3D-2.1 MLX — Forward Pass (Stage 2: Texture Synthesis)

End-to-end data flow from a reference image + 3D mesh to a textured GLB.
All tensors are in MLX (NHWC), all weights live on Apple Silicon's
unified memory.

```
                  REFERENCE IMAGE              MESH (.glb)
                   (PIL, 512×512)              (Trimesh, native UVs)
                          │                           │
                          │                           ▼
                          │                ┌─────────────────────┐
                          │                │  MeshRenderMLX      │
                          │                │  (Metal rasterizer) │
                          │                └─────────┬───────────┘
                          │                          │
                          │                  6 azim × 1 elev (+ top/bot)
                          │                          │
                          │           ┌──────────────┼─────────────────┐
                          │           ▼              ▼                 ▼
                          │     normal_maps    position_maps    alpha (face IDs)
                          │     (6, H, W, 3)   (6, H, W, 3)     used for view sel.
                          │           │              │
                          │           ▼              ▼
                          │     ┌───────────────────────────────┐
                          │     │ HunyuanPaintPipelineMLX        │
                          │     │ .__call__                      │
                          │     │  VAE.encode (×3, frozen),     │
                          │     │  posterior sample × 0.18215   │
                          │     │  → ref_latents (1, 1, h, w, 4)│
                          │     │    embeds_normal, embeds_      │
                          │     │    position (1, 6, h, w, 4)   │
                          │     │  + fp16 position_maps (no VAE)│
                          │     └──────────────┬────────────────┘
                          ▼                    │
                ┌─────────────────────┐        │
                │ DINOv2 (frozen),    │        │
                │ 224 px crop, in the │        │
                │ wrapper → (1,257,C) │        │
                └──────────┬──────────┘        │
                           │                   │
                           ▼                   ▼
                ┌──────────────────────────────────────────────┐
                │ 3 guidance batches: [uncond, ref, full]       │
                │  every condition repeated ×3                  │
                │  ref_scale = [0, 1, 1]                        │
                │  dino_hidden_states = [0, 0, dino]            │
                │  prompt_embeds = learned tokens (3, 2, 77, C) │
                │   (albedo, mr; negative = positive)           │
                └──────────────┬───────────────────────────────┘
                               │
                               ▼
┌───────────────────────────────────────────────────────────────────┐
│  HunyuanPaintPipelineMLX.denoise (15 steps, UniPC, v_prediction)  │
│                                                                   │
│   latents ~ N(0,1) shape (n_pbr*n_views, h, w, 4) = (12, h, w, 4)│
│   cache = {}                                                      │
│                                                                   │
│   for t in scheduler.timesteps:                                   │
│     sample = latents repeated ×3 → (3, 2, 6, h, w, 4)            │
│                                                                   │
│     ┌──── UNet2p5DConditionModelMLX (one call, 36 samples) ────┐  │
│     │ sample = concat(sample, embeds_normal, embeds_position)  │  │
│     │        → (36, h, w, 12)                                  │  │
│     │ first call only, kept in cache:                          │  │
│     │  position_voxel_indices = calc_multires_voxel_idxs(      │  │
│     │     position_maps), levels [4096, 1024, 256, 64] tokens  │  │
│     │  dino_hidden_states_proj = ImageProjModel([0, 0, dino])  │  │
│     │     → (3, 1028, C)                                       │  │
│     │  condition_embed_dict: unet_dual(ref_latents, t=0,       │  │
│     │     learned_text_clip_ref), mode "w" → norm1 output of   │  │
│     │     each of the 16 transformer blocks                    │  │
│     │ noise_pred = unet(sample, t, text, mode "r", ...)        │  │
│     └──────────────────────────────────────────────────────────┘  │
│                                                                   │
│     uncond, ref, full = noise_pred.chunk(3)                       │
│     view_scale = cam_mapping(azim); the reference pipeline        │
│     passes no azimuths, so it is 1 for every view                 │
│     guided = uncond + g · vs · (ref  - uncond)                    │
│                     + g · vs · (full - ref)                       │
│                                                                   │
│     latents = scheduler.step(guided, t, latents)                  │
└───────────────────────────────────────────────────────────────────┘
                               │
                               ▼
                ┌────────────────────────────┐
                │ VAE.decode (12 images)      │
                │ → albedo (6, 512, 512, 3)   │
                │   mr     (6, 512, 512, 3)   │
                └─────────────┬───────────────┘
                              │
                              ▼
                ┌────────────────────────────┐
                │ RealESRGAN x4 (MLX)         │
                │ → 512² → 2048² per view     │
                └─────────────┬───────────────┘
                              │
                              ▼
                ┌────────────────────────────────────────┐
                │  back_project (per view)               │
                │  for each view: project_texture,        │
                │     project_cos_map, boundary           │
                │  cos = view_weight * (cos**bake_exp)    │
                └─────────────┬──────────────────────────┘
                              │
                              ▼
                ┌────────────────────────────────────────┐
                │  fast_bake_texture                      │
                │  cosine-weighted blend across all views │
                │  (matches PT MeshRender.fast_bake_texture)│
                │  → atlas (4096, 4096, 3) + trust mask   │
                └─────────────┬──────────────────────────┘
                              │
                              ▼
                ┌────────────────────────────────────────┐
                │  uv_inpaint (mesh-aware)                │
                │  1. meshVerticeInpaint (Python port of  │
                │     mesh_inpaint_processor.cpp):        │
                │       - seed vtx_color from texels      │
                │       - propagate via 3D adjacency      │
                │       - stamp each vertex on its texel  │
                │  2. cv2.INPAINT_NS radius=3 fills the   │
                │     rest of the atlas                   │
                │  (same two steps as PT uv_inpaint)      │
                └─────────────┬──────────────────────────┘
                              │
                              ▼
                ┌────────────────────────────┐
                │  set_texture(atlas, force_set=True)     │
                │  set_texture_mr(atlas_mr)               │
                │  save_mesh(.obj, downsample=True)       │
                │    → OBJ + MTL + 2048² JPEG maps        │
                │  convert_obj_to_glb → .glb (trimesh)    │
                └────────────────────────────────────────┘
```

## UNet (one call per step) — internal data flow

`B` is the number of guidance batches (3). The transformer blocks are
`Basic2p5DTransformerBlock`s (`unet/modules_mlx.py`) wrapping the
diffusers blocks; what they receive comes through
`cross_attention_kwargs`.

```
sample (B*n_pbr*n_views, h, w, 12)
   │
   ▼
conv_in → (B*n_pbr*n_views, h, w, 320)
   │
   ├─────────────────────── DownBlocks (3 cross-attn + 1 plain) ──────┐
   │                                                                  │
   │  CrossAttnDownBlock2D × 3:                                        │
   │    for each ResNet+Transformer pair:                              │
   │      hidden = ResNet(hidden, temb)                                │
   │      hidden = Transformer2DModel(hidden, text,                    │
   │                                  cross_attention_kwargs)          │
   │        norm + proj_in                                              │
   │        for each transformer_block:                                │
   │          ┌────── Basic2p5DTransformerBlock ──────┐               │
   │          │  norm_hs = norm1(hidden)               │               │
   │          │                                        │               │
   │          │  ─ Step 1: SELF-ATTN (MDA) ─           │               │
   │          │    SelfAttnProcessor2_0, on            │               │
   │          │    (B, n_pbr, n_views, L, C):          │               │
   │          │      albedo: attn1.{to_q,k,v,out}      │               │
   │          │      mr: attn1.processor.{q,k,v,out}_mr│               │
   │          │    hidden += attn_out                  │               │
   │          │                                        │               │
   │          │  ─ Step 2: REFERENCE-ATTN ─            │               │
   │          │    mode "w" (unet_dual): store norm_hs │               │
   │          │      in condition_embed_dict[layer]    │               │
   │          │    mode "r":                           │               │
   │          │      query = albedo half of norm_hs    │               │
   │          │      ref_ctx = condition_embed_dict[   │               │
   │          │                  layer_name]           │               │
   │          │      RefAttnProcessor2_0: one sdpa over │               │
   │          │        V = [to_v(ref), to_v_mr(ref)]    │               │
   │          │        cut per head, then split:        │               │
   │          │        1st half → to_out, 2nd → to_out_mr│              │
   │          │      hidden += ref_scale · both outputs│               │
   │          │        (ref_scale 0 for the uncond batch)│              │
   │          │                                        │               │
   │          │  ─ Step 3: MULTIVIEW-ATTN (RoPE 3D) ─  │               │
   │          │    if num_in_batch > 1:                │               │
   │          │      mv_input = norm_hs.reshape(B*n_pbr, n_views*L, C) │
   │          │      PoseRoPEAttnProcessor2_0:         │               │
   │          │      Q,K = rotate(Q,K, voxel_indices, voxel_res)       │
   │          │      mv_out = sdpa(Q, K, V) (flash-style)              │
   │          │      hidden += mva_scale · mv_out      │               │
   │          │                                        │               │
   │          │  ─ Step 4: CROSS-ATTN (text) ─         │               │
   │          │    norm2_hs = norm2(hidden)            │               │
   │          │    hidden += attn2(norm2_hs, text)     │               │
   │          │                                        │               │
   │          │  ─ Step 5: DINO CROSS-ATTN ─            │               │
   │          │    hidden += attn_dino(norm2_hs,        │               │
   │          │                dino_hidden_states)     │               │
   │          │                                        │               │
   │          │  ─ Step 6: FFN ─                        │               │
   │          │    hidden += ff(norm3(hidden))         │               │
   │          └────────────────────────────────────────┘               │
   │        proj_out + residual                                        │
   │      output_states.append(hidden)                                 │
   │    Downsample2D                                                   │
   │                                                                   │
   │  DownBlock2D × 1 (no attention):                                  │
   │    ResNet × 2                                                     │
   │                                                                   │
   ▼                                                                   │
mid_block (UNetMidBlock2DCrossAttn)                                    │
   ResNet → Transformer (same 6-step block) → ResNet                   │
   │                                                                   │
   ▼                                                                   │
   ├─────────────────── UpBlocks (1 plain + 3 cross-attn) ◀────────────┘
   │  UpBlock2D × 1 (concat skip + ResNet × 3 + Upsample)
   │  CrossAttnUpBlock2D × 3 (concat skip + ResNet+Transformer × 3 + Upsample)
   │
   ▼
conv_norm_out + SiLU + conv_out → (B*n_pbr*n_views, h, w, 4) noise prediction
```

## Porting principle: match PT config exactly

During development we drifted from the PT reference config (introduced
`fast_bake_texture(mode="face_wta")`, `uv_inpaint(method="edt")`,
increased `max_num_view`, halved `render_size`/`texture_size`). Each
deviation was added to "work around" an artifact — and each one
silently masked a still-unfixed port bug upstream. Re-aligning the
defaults with PT after the port bugs were resolved sharpened every
view, eliminated UV seam cracks, and matched PT quality.

**Rule**: the first working version must match the reference config
exactly. Only deviate when there is a target-framework constraint
documented in code, and drop the deviation once the constraint is gone:
the UV atlas used to be rasterized in 4 × 4 tiles to fit the Metal
command-buffer budget, which shifted its texel grid by up to 0.75 texel,
and stayed that way after the rasterizer could do 4096² in one pass.
Every other config-level "knob" is almost certainly a port bug waiting
to be found.

### Documented deviations from upstream behavior

- **RealESRGAN channel order**: upstream feeds RGB (`np.array(PIL)`)
  into `RealESRGANer.enhance()`, which assumes cv2-BGR input and does
  `cvtColor(BGR2RGB)` before the net and the inverse swap after — so
  the reference super-resolves each view with R and B swapped, then
  restores the order. This is an upstream bug (the net is trained on
  RGB). The MLX port feeds the net proper RGB and does NOT emulate the
  double swap. Decision 2026-07-17.

  Measured on the case_2 reference (512→2048, real weights, MLX net
  run both ways): mean |diff| 1.3/255, p99 = 20, local max 152/255,
  23% of pixels off by >2, spread evenly across channels (R 1.55 /
  G 1.09 / B 1.36). The two outputs are perceptually indistinguishable
  — tones and sharpness match — but the divergence concentrates on
  high-frequency detail (edges, specular highlights), where the net
  reconstructs slightly different micro-detail depending on channel
  order. So the impact is perceptually negligible yet far larger than
  rounding noise locally: pixel-exact parity against PT's SR output is
  impossible by construction, and SR comparisons must be perceptual,
  not max_abs.

- **Renderer (`mesh_render_mlx.py`)**: a method-by-method port of
  `MeshRender.py` (same names, order and signatures, checked by
  `test_mesh_render_mlx.py::TestMirrorsTheReference`; same outputs,
  checked against the reference class by `test_mesh_render_parity.py`).
  What differs is marked `MLX:` in the code:
  - Tensors of the bake path (`extract_textiles` buffers, `back_project`,
    merging, stored textures) are numpy arrays, not `mx.array`: boolean
    masks and scatter writes of data-dependent size have no MLX form.
  - `back_project` returns `boundary_map` as (H, W, 1) with
    `back_sample` too; the reference leaves it flat in that branch only.
  - `color_rgb_to_srgb` accepts a PIL image; the reference's PIL branch
    calls `torch.tesnor` and cannot run.
  - `extract_textiles` skips the vertex normals the reference
    interpolates and then overwrites on every covered texel.
  - A view of constant depth normalizes to 0 instead of NaN, and
    `fast_bake_texture` does not evaluate 0 / 0 for a view that covers
    nothing; the results are the same.
  - `device` and `to()` are kept for the signature and do nothing.

- **Pipeline (`textureGenPipeline_mlx.py`, `utils/pipeline_utils_mlx.py`,
  `utils/multiview_utils_mlx.py`, `utils/image_super_utils_mlx.py`,
  `DifferentiableRenderer/mesh_utils_mlx.py`)**: statement-by-statement
  ports of the reference files, compared with them by
  `test_paint_pipeline_mirrors_reference.py`. What differs is marked
  `MLX:` in the code:
  - **GLB conversion.** The reference imports the OBJ in Blender and
    exports the scene; `convert_obj_to_glb` builds the same content with
    trimesh: the OBJ's vertices and UVs, smooth vertex normals, a
    double-sided metallic-roughness material from the maps the MTL names.
    The textures are stored as PNG, lossless copies of the JPEG files
    (trimesh would re-compress a JPEG at quality 75). `AUTO_SMOOTH` needs
    Blender's split normals and returns False. The OBJ, the MTL and the
    JPEG maps themselves are written by the reference code, byte for byte.
  - **Weights.** `multiview_pretrained_path` names the converted weights
    (one repository or directory for the UNet, the VAE, DINOv2 and
    RealESRGAN); `realesrgan_ckpt_path` and `dino_ckpt_path` name files
    in it. The MLX model carries the scheduler that the reference wrapper
    sets up itself.
  - `multiview_cfg_path` is absolute, so the pipeline does not depend on
    the working directory.
  - `mlx_cache_limit_gb` and `_apply_mlx_cache_limit` (the reference
    empties the CUDA cache at that point).
  - `__call__` accepts a list of images; the reference leaves
    `image_prompt` unbound for a list and fails.
  - Reproduced as they are upstream: only the first two views are resized
    to `render_size` before the bake (`range(len(enhance_images))` counts
    the two maps, not the views; no effect at `resolution=512`, where the
    super-resolved views are already 2048 px); the keyword of
    `texture_inpaint` is spelled `defualt`; `Hunyuan3DPaintPipelineMLX()`
    without a config fails, as `Hunyuan3DPaintPipeline()` does.

## Critical invariants (learned the hard way)

Two classes of subtle bugs produced visibly degraded output for us; both
follow the same pattern — **a norm tensor is computed once and every
attention path in that step must reuse it, never recompute against the
updated hidden_states**:

1. **norm1 invariant**: in each transformer block, `norm1(hidden_states)`
   is computed once. Self-attn (or MDA), reference-attn, and multiview-
   attn all consume that single `norm_hs`. The block's hidden_states
   accumulates additive updates from each attention but `norm_hs` itself
   is NEVER recomputed inside the block.

2. **norm2 invariant**: same for `norm2`. Computed once. Text cross-attn
   AND DINO cross-attn both consume the pre-attn2 `norm2_hs`.
   Recomputing after attn2 feeds DINO a signal off by attn2's residual,
   which weakens the reference/style conditioning downstream.

Other PT-parity traps to watch for when porting:

- **VAE encode/decode scale**: as in diffusers, `vae.encode()` returns
  the posterior and `vae.decode()` takes unscaled latents. The pipeline
  code multiplies the *sample* of the posterior by `scaling_factor`
  (`encode_images`) and divides the latents by it before decoding, once
  each.
- **Two random streams**: the initial latents come from the `generator`
  passed to the pipeline (a PRNG key, `mx.random.key(0)` in the wrapper);
  the three
  posterior samples come from the global `mx.random` stream, which the
  wrapper seeds (`seed_everything(0)`), in the reference order:
  reference image, normal maps, position maps.
- **`position_voxel_indices` lookup key**: indexed by the *multiview*
  sequence length `n_views * L`, not per-view `L` — matches
  `multivew_hidden_states.shape[1]` in PT's modules.py.
- **Dual-stream reference UNet**: the checkpoint ships BOTH a main
  `unet.*` (2.5D) AND a vanilla `unet_dual.*` (plain SD 2.1) for
  reference feature extraction. Must load both.
- **Guidance batches, DINO/ref routing**: the three predictions come
  from one UNet call on a batch of three, `[uncond, ref, full]`. uncond
  has no ref; ref has ref only; full has ref and DINO. "No ref" is
  `ref_scale = 0`: the reference attention runs and its output is
  multiplied by 0. "No DINO" means *zero DINO states*, set before
  the projection (`pipeline.py:307-312`): uncond and ref still run
  `attn_dino`, over `ImageProjModel(0)`, which is not zero (bias +
  LayerNorm). Skipping the attention in those batches is a different
  model. Passing DINO to both ref AND full collapses the `full - ref`
  guidance term.
- **Checkpoint names vs module names**: the converted
  `paint_unet.safetensors` flattens the wrapped block
  (`transformer_blocks.0.attn1...` for
  `transformer_blocks.0.transformer.attn1...`) and the output projections
  (`to_out.weight` for `to_out.0.weight`).
  `UNet2p5DConditionModelMLX.from_pretrained` renames the keys and loads
  with `strict=True`: a parameter the checkpoint does not cover is an
  error, not a silently random layer.
- **DINOv2**: the reference wrapper feeds it the `AutoImageProcessor`
  output: shortest edge to 256 (PIL bicubic), 224 px center crop, hence
  257 tokens. The position embeddings are resized with plain bicubic
  interpolation, **without antialiasing**; with `antialias=True` the
  tokens are off by 11% and the error was once blamed on the 224 px
  input.
- **Reference attention value layout**: `RefAttnProcessor2_0` does not
  run one attention per material. It concatenates the values on the
  channel axis, `[to_v(ref), to_v_mr(ref)]`, reshapes that to
  `(heads, 2 * head_dim)` and splits the output in two. Head `h`
  therefore gets the chunks `2h` and `2h + 1` of the concatenation: with 5
  heads, `to_out` receives the albedo values of heads 0, 2, 4 and the mr
  values of heads 1, 3, and `to_out_mr` the rest. The checkpoint was
  trained with it. A per-material attention loads the same weights without
  complaint and is 32% off on the noise prediction.
- **Voxel indices are an fp16 computation with a side effect**:
  `compute_discrete_voxel_indice` starts with `position = position.half()`,
  which is the caller's tensor when it is already fp16 (the pipeline's
  case), and then zeroes the background in place. The first, finest
  resolution masks the background; the three coarser ones see it as valid
  zeros and average it into the cells of the silhouette. The cell sums
  accumulate in float32 and are rounded to fp16 (torch, CUDA and CPU);
  MLX sums half arrays in half, which is off by several units over a
  4,096 pixel cell. Computed "cleanly" in float32, 22% to 94% of the
  indices of the object differ on `case_2`, depending on the level, and
  the unconditional prediction of a two-view test is 9% off.
- **Two GroupNorm epsilons in the UNet**: the resnets use the config's
  `norm_eps` (1e-5), the `Transformer2DModel` norm is built with 1e-6.
- **Output quantization**: `VaeImageProcessor` converts to float32 and
  rounds to 8 bits. A plain `astype(uint8)` truncates.
- **Diffusers `attention_head_dim`**: is a misnomer — it's the number
  of heads, not per-head dim. `head_dim = channels // attention_head_dim`.

## Tensor shapes for default config (resolution=512, 6 views, 2 PBR materials)

| Stage | Tensor | Shape | Notes |
|-------|--------|-------|-------|
| Conditioning | normal_maps (PIL) | 6 × (512, 512, 3) | RGB float [0,1] |
| Conditioning | position_maps (PIL) | 6 × (512, 512, 3) | RGB float [0,1] |
| Conditioning | reference (PIL) | (512, 512, 3) | white background |
| VAE encoded | z_normal | (6, 64, 64, 4) | posterior sample × 0.18215 |
| VAE encoded | z_pos | (6, 64, 64, 4) | posterior sample × 0.18215 |
| Voxel idx | level 0 | (1, 6×4096, 3), vox_res=512 | for L=4096 multiview attn |
| Voxel idx | level 1 | (1, 6×1024, 3), vox_res=256 | for L=1024 |
| Voxel idx | level 2 | (1, 6×256, 3), vox_res=128 | for L=256 |
| Voxel idx | level 3 | (1, 6×64, 3), vox_res=64 | for L=64 |
| DINOv2 | dino_hidden_states | (1, 257, 1536) | 224 px crop, from `Dino_v2MLX` in the wrapper |
| DINOv2 | dino_proj | (3, 1028, 1024) | ImageProjModel of [0, 0, dino]: 4 tokens per DINO token |
| Ref features | per block | dict[16 blocks] → (3, 4096, C) at L0 | from unet_dual, one row per guidance batch |
| Latent init | latents | (12, 64, 64, 4) | n_pbr × n_views |
| UNet input | sample | (36, 64, 64, 12) | 3 guidance batches × (latent + z_normal + z_pos) |
| UNet output | noise_pred | (36, 64, 64, 4) | per batch, material and view |
| Decoded | albedo[i] | (512, 512, 3) | uint8 RGB |
| Super-res | albedo[i] | (2048, 2048, 3) | RealESRGAN x4 |
| Bake atlas | albedo atlas | (4096, 4096, 3) | float [0,1] |
| Saved maps | textured*.jpg | (2048, 2048) | atlas halved by `save_mesh(downsample=True)` |

## Key references in the codebase

| Component | File |
|-----------|------|
| Pipeline orchestration | `hy3dpaint/textureGenPipeline_mlx.py` |
| View selection, bake and inpaint steps | `hy3dpaint/utils/pipeline_utils_mlx.py` |
| Multiview diffusion wrapper (sizes, steps, guidance, seed) | `hy3dpaint/utils/multiview_utils_mlx.py` |
| `HunyuanPaintPipelineMLX`: conditioning, guidance, denoising loop, decode (port of `hunyuanpaintpbr/pipeline.py`) | `hy3dpaint/hunyuanpaintpbr_mlx/pipeline_mlx.py` |
| What the pipeline inherits from diffusers (`StableDiffusionPipeline` methods, `VaeImageProcessor`) | `hy3dpaint/hunyuanpaintpbr_mlx/diffusers_mlx.py` |
| `UNet2p5DConditionModelMLX`, `Basic2p5DTransformerBlock` + 6-step forward, `ImageProjModel`, `Dino_v2MLX`, voxel indices, weight loading (port of `unet/modules.py`) | `hy3dpaint/hunyuanpaintpbr_mlx/unet/modules_mlx.py` |
| `SelfAttnProcessor2_0`, `RefAttnProcessor2_0`, `PoseRoPEAttnProcessor2_0`, RoPE (port of `unet/attn_processor.py`) | `hy3dpaint/hunyuanpaintpbr_mlx/unet/attn_processor_mlx.py` |
| Plain SD 2.1 UNet (diffusers `UNet2DConditionModel`) | `hy3dpaint/hunyuanpaintpbr_mlx/unet/unet_mlx.py` |
| Its blocks: `Attention`, `BasicTransformerBlock`, resnets | `hy3dpaint/hunyuanpaintpbr_mlx/unet/blocks_mlx.py` |
| VAE | `hy3dpaint/hunyuanpaintpbr_mlx/vae_mlx.py` |
| DINOv2 and its image processor | `hy3dpaint/hunyuanpaintpbr_mlx/dino_mlx.py` |
| Reference and MLX files have the same classes, methods and signatures | `hy3dpaint/tests/test_paint_pipeline_mirrors_reference.py` |
| Reference pipeline vs MLX, same noise (manual) | `hy3dpaint/tests/compare_paint_pipeline_pytorch.py` |
| UniPC scheduler (v_prediction) | `hy3dpaint/hunyuanpaintpbr_mlx/scheduler_mlx.py` |
| Metal rasterizer + bake | `hy3dpaint/DifferentiableRenderer/mesh_render_mlx.py` |
| Mesh load, OBJ/MTL writer, GLB conversion | `hy3dpaint/DifferentiableRenderer/mesh_utils_mlx.py` |
| Mesh-aware UV inpaint | `hy3dpaint/DifferentiableRenderer/mesh_inpaint_py.py` |
| RealESRGAN super-res | `hy3dpaint/utils/image_super_utils_mlx.py` |
