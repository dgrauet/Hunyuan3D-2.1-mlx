"""Tests for the 2.5D parts of the paint UNet against the reference code.

The plain SD 2.1 UNet was compared with diffusers early on. The parts that
``hunyuanpaintpbr/unet/modules.py`` adds to it were not, and two of them
did not compute what the reference computes: the reference attention
(``RefAttnProcessor2_0``) and the voxel indices of the multiview RoPE.

Two kinds of tests here:

- without torch (these run in CI): the layout of the reference attention
  and the arithmetic of the voxel indices, on cases worked out by hand;
- with torch, diffusers and einops installed: the MLX code against the
  reference classes and functions themselves, with random weights.
"""

import os
import sys
import types

import mlx.core as mx
import numpy as np
import pytest

HY3DPAINT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HY3DPAINT)

from hunyuanpaintpbr_mlx.load_model import _enhance_transformer_block  # noqa: E402
from hunyuanpaintpbr_mlx.unet.attn_processor_mlx import RefAttnProcessor2_0  # noqa: E402
from hunyuanpaintpbr_mlx.unet.blocks_mlx import (  # noqa: E402
    Attention,
    BasicTransformerBlock,
    ResnetBlock2D,
    Transformer2DModel,
)
from hunyuanpaintpbr_mlx.unet.voxel_indices import (  # noqa: E402
    calc_multires_voxel_idxs,
    compute_discrete_voxel_indice,
)


@pytest.fixture(scope="module")
def reference():
    """The reference ``unet.modules`` and ``unet.attn_processor`` modules.

    Imported without the package ``__init__``, which pulls the training
    code (pytorch_lightning). ``SelfAttnProcessor2_0`` moves its input to
    ``"cuda:0"``; that move is dropped for the duration of the tests.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("einops")
    pytest.importorskip("transformers")

    saved = {name: sys.modules.get(name) for name in ("hunyuanpaintpbr", "hunyuanpaintpbr.unet")}
    for name, sub in (("hunyuanpaintpbr", ""), ("hunyuanpaintpbr.unet", "unet")):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(HY3DPAINT, "hunyuanpaintpbr", sub)]
        sys.modules[name] = package
    import importlib

    modules = importlib.import_module("hunyuanpaintpbr.unet.modules")
    attn_processor = importlib.import_module("hunyuanpaintpbr.unet.attn_processor")

    tensor_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        args = tuple(a for a in args if not (isinstance(a, str) and a.startswith("cuda")))
        return tensor_to(self, *args, **kwargs) if args or kwargs else self

    torch.Tensor.to = to
    yield types.SimpleNamespace(torch=torch, modules=modules, attn_processor=attn_processor)
    torch.Tensor.to = tensor_to
    for name in list(sys.modules):
        if name == "hunyuanpaintpbr" or name.startswith("hunyuanpaintpbr."):
            del sys.modules[name]
    for name, module in saved.items():
        if module is not None:
            sys.modules[name] = module


def _mlx_key(key):
    """A state-dict key of the reference block as the MLX block names it."""
    key = key.removeprefix("transformer.")
    key = key.replace("to_out.0.", "to_out.").replace("to_out_mr.0.", "to_out_mr.")
    return key.replace("ff.net.0.proj.", "ff.proj_in.").replace("ff.net.2.", "ff.proj_out.")


def _load(module, state_dict):
    module.load_weights([(_mlx_key(k), mx.array(v.numpy())) for k, v in state_dict.items()])


# ---------------------------------------------------------------------------
# Reference attention
# ---------------------------------------------------------------------------


def _identity_attention(dim, heads):
    """An attention whose weights are all uniform and whose projections are identities."""
    attn = Attention(query_dim=dim, heads=heads, dim_head=dim // heads)
    attn.processor = RefAttnProcessor2_0(query_dim=dim)
    eye = mx.eye(dim)
    attn.update(
        {
            "to_q": {"weight": mx.zeros((dim, dim))},  # equal scores: the output is the mean of the values
            "to_k": {"weight": eye},
            "to_v": {"weight": eye},
            "to_out": {"weight": eye, "bias": mx.zeros((dim,))},
            "processor": {
                "to_v_mr": {"weight": 10 * eye},
                "to_out_mr": {"weight": eye, "bias": mx.zeros((dim,))},
            },
        }
    )
    return attn


class TestRefAttnProcessor2_0:
    def test_returns_one_output_per_material(self):
        attn = Attention(query_dim=32, heads=4, dim_head=8)
        attn.processor = RefAttnProcessor2_0(query_dim=32)
        out = attn.processor(attn, mx.random.normal((2, 6, 32)), encoder_hidden_states=mx.random.normal((2, 9, 32)))
        assert out.shape == (2, 2, 6, 32)

    def test_value_layout_is_the_reference_one(self):
        """Head h gets the chunks 2h and 2h+1 of [to_v(x), to_v_mr(x)].

        With 2 heads of 1 channel and reference features whose mean is
        (a0, a1), the values are [a0, a1, 10*a0, 10*a1]: head 0 gets
        (a0, a1), head 1 gets (10*a0, 10*a1). The first channel of every
        head goes to ``to_out``, the second to ``to_out_mr``.
        """
        attn = _identity_attention(dim=2, heads=2)
        reference_features = mx.array([[[1.0, 2.0], [3.0, 6.0]]])  # mean (2, 4)
        out = attn.processor(attn, mx.zeros((1, 3, 2)), encoder_hidden_states=reference_features)

        assert np.allclose(np.array(out[0, 0]), [[2.0, 20.0]] * 3)  # to_out: a0, m0
        assert np.allclose(np.array(out[0, 1]), [[4.0, 40.0]] * 3)  # to_out_mr: a1, m1
        # A per-material attention would return (a0, a1) and (m0, m1).
        assert not np.allclose(np.array(out[0, 0]), [[2.0, 4.0]] * 3)

    def test_value_layout_with_an_odd_number_of_heads(self):
        """5 heads, as in the first UNet level: to_out gets a0 a2 a4 m1 m3."""
        heads = 5
        attn = _identity_attention(dim=heads, heads=heads)
        a = np.arange(1.0, heads + 1.0, dtype=np.float32)  # a_h = h + 1, m_h = 10 * a_h
        out = attn.processor(attn, mx.zeros((1, 2, heads)), encoder_hidden_states=mx.array(a[None, None]))

        concatenated = np.concatenate([a, 10 * a])
        assert np.allclose(np.array(out[0, 0, 0]), concatenated[0::2])
        assert np.allclose(np.array(out[0, 1, 0]), concatenated[1::2])
        assert np.allclose(np.array(out[0, 0, 0]), [1, 3, 5, 20, 40])

    def test_keeps_fp16(self):
        attn = Attention(query_dim=32, heads=4, dim_head=8)
        attn.processor = RefAttnProcessor2_0(query_dim=32)
        attn.set_dtype(mx.float16)
        x = mx.random.normal((1, 6, 32)).astype(mx.float16)
        assert attn.processor(attn, x, encoder_hidden_states=x).dtype == mx.float16

    def test_matches_the_reference_processor(self, reference):
        torch = reference.torch
        from diffusers.models.attention_processor import Attention as TorchAttention

        dim, heads, head_dim = 80, 5, 16
        torch.manual_seed(0)
        processor = reference.attn_processor.RefAttnProcessor2_0(
            query_dim=dim, heads=heads, dim_head=head_dim, pbr_setting=["albedo", "mr"]
        )
        ref = TorchAttention(query_dim=dim, heads=heads, dim_head=head_dim, out_bias=True, processor=processor)
        for p in ref.parameters():
            torch.nn.init.normal_(p, std=0.2)
        hidden_states = torch.randn(2, 12, dim)
        encoder_hidden_states = torch.randn(2, 7, dim)
        with torch.no_grad():
            expected = ref(hidden_states, encoder_hidden_states=encoder_hidden_states).numpy()

        attn = Attention(query_dim=dim, heads=heads, dim_head=head_dim)
        attn.processor = RefAttnProcessor2_0(query_dim=dim)
        _load(attn, ref.state_dict())
        out = attn.processor(
            attn, mx.array(hidden_states.numpy()), encoder_hidden_states=mx.array(encoder_hidden_states.numpy())
        )
        assert out.shape == expected.shape == (2, 2, 12, dim)
        assert np.abs(np.array(out) - expected).max() < 1e-4


# ---------------------------------------------------------------------------
# The whole 2.5D transformer block
# ---------------------------------------------------------------------------


class TestBasic2p5DTransformerBlock:
    @pytest.mark.parametrize("with_reference", [True, False])
    def test_matches_the_reference_block(self, reference, with_reference):
        """MDA, reference, multiview (RoPE), text and DINO attention, in mode "r"."""
        torch = reference.torch
        from diffusers.models.attention import BasicTransformerBlock as TorchBlock

        dim, heads, head_dim, cross_dim = 80, 5, 16, 24
        n_pbr, n_views, tokens = 2, 3, 16
        torch.manual_seed(1)
        ref = reference.modules.Basic2p5DTransformerBlock(
            TorchBlock(dim, heads, head_dim, cross_attention_dim=cross_dim),
            "layer",
            use_ma=True,
            use_ra=True,
            use_mda=True,
            use_dino=True,
            pbr_setting=["albedo", "mr"],
        ).eval()
        for p in ref.parameters():  # the added attentions start from zero outputs
            torch.nn.init.normal_(p, std=0.15)

        hidden_states = torch.randn(n_pbr * n_views, tokens, dim)
        encoder_hidden_states = torch.randn(n_pbr * n_views, 7, cross_dim)
        condition_embed = torch.randn(1, 11, dim)
        dino_hidden_states = torch.randn(1, 9, cross_dim)
        voxel_indices = torch.randint(0, 32, (1, n_views * tokens, 3))
        with torch.no_grad():
            expected = ref(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs={
                    "mode": "r",
                    "num_in_batch": n_views,
                    "dino_hidden_states": dino_hidden_states,
                    "condition_embed_dict": {"layer": condition_embed},
                    "mva_scale": 1.0,
                    "ref_scale": torch.as_tensor([1.0 if with_reference else 0.0]),
                    "position_voxel_indices": {
                        n_views * tokens: {"voxel_indices": voxel_indices, "voxel_resolution": 32}
                    },
                },
            ).numpy()

        block = BasicTransformerBlock(dim, heads, head_dim, cross_attention_dim=cross_dim)
        _enhance_transformer_block(block, dim, cross_dim)
        block._block_id = "layer"
        _load(block, ref.state_dict())
        kwargs = dict(
            n_views=n_views,
            n_pbr=n_pbr,
            dino_features=mx.broadcast_to(mx.array(dino_hidden_states.numpy()), (n_pbr * n_views, 9, cross_dim)),
            position_voxel_indices={
                n_views * tokens: {"voxel_indices": mx.array(voxel_indices.numpy()), "voxel_resolution": 32}
            },
        )
        if with_reference:  # ref_scale 0 is "no reference features" in the MLX loop
            kwargs["ref_features"] = {"layer": mx.array(condition_embed.numpy())}
        out = block(mx.array(hidden_states.numpy()), mx.array(encoder_hidden_states.numpy()), **kwargs)

        assert np.abs(np.array(out) - expected).max() < 2e-4 * np.abs(expected).max()


# ---------------------------------------------------------------------------
# Normalization epsilons
# ---------------------------------------------------------------------------


class TestNormEps:
    def test_transformer_group_norm_uses_the_diffusers_eps(self):
        """diffusers builds Transformer2DModel.norm with eps=1e-6."""
        transformer = Transformer2DModel(num_attention_heads=2, attention_head_dim=16, in_channels=32)
        assert transformer.norm.eps == 1e-6

    def test_resnet_group_norms_keep_the_unet_eps(self):
        resnet = ResnetBlock2D(32, 32)
        assert resnet.norm1.eps == resnet.norm2.eps == 1e-5


# ---------------------------------------------------------------------------
# Voxel indices
# ---------------------------------------------------------------------------


def _position_maps(n_views=2, size=64, seed=0):
    """(1, N, 3, H, W) fp16 maps: a disc of positions on a background of ones, 8-bit levels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    maps = []
    for v in range(n_views):
        r = np.sqrt((xx - 0.45 - 0.05 * v) ** 2 + (yy - 0.5) ** 2)
        p = np.stack([xx, yy, np.clip(0.9 - r, 0, 1)]) * 0.9 + rng.uniform(0, 0.05, (3, size, size))
        p[:, r > 0.35] = 1.0
        maps.append(np.round(p * 255) / 255)
    return np.stack(maps)[None].astype(np.float32).astype(np.float16)


class TestComputeDiscreteVoxelIndice:
    def test_shape_and_dtype(self):
        out = compute_discrete_voxel_indice(_position_maps(), grid_resolution=8, voxel_resolution=64)
        assert out.shape == (1, 2, 3, 8, 8) and out.dtype == np.int32
        assert out.min() >= 0 and out.max() <= 63

    def test_cell_mean_of_the_valid_pixels(self):
        position = np.ones((1, 1, 3, 4, 4), dtype=np.float16)  # one 4x4 cell of background
        position[0, 0, :, 0, :] = np.array([0.25, 0.5, 0.75], dtype=np.float16)[:, None]  # 4 valid pixels
        out = compute_discrete_voxel_indice(position.copy(), grid_resolution=1, voxel_resolution=101)
        assert out[0, 0, :, 0, 0].tolist() == [25, 50, 75]

    def test_cells_with_too_few_valid_pixels_are_zero(self):
        """Fewer than a sixteenth of the cell: no position."""
        position = np.ones((1, 1, 3, 8, 8), dtype=np.float16)
        position[0, 0, :, 0, :3] = 0.5  # 3 valid pixels of 64, the threshold is 4
        assert not compute_discrete_voxel_indice(position.copy(), 1, 101).any()
        position[0, 0, :, 0, :4] = 0.5
        assert compute_discrete_voxel_indice(position.copy(), 1, 101)[0, 0, :, 0, 0].tolist() == [50, 50, 50]

    def test_a_pixel_with_one_channel_at_one_is_background(self):
        position = np.full((1, 1, 3, 4, 4), 0.5, dtype=np.float16)
        position[0, 0, 2] = 1.0  # z == 1 everywhere
        assert not compute_discrete_voxel_indice(position.copy(), 1, 101).any()

    def test_fp16_maps_are_edited_in_place(self):
        """``position.half()`` is the tensor itself: the background becomes 0 for the caller."""
        position = _position_maps()
        background = (position == 1).any(axis=2, keepdims=True)
        assert background.any()
        compute_discrete_voxel_indice(position, grid_resolution=8, voxel_resolution=64)
        assert not (position == 1).any()
        assert (position[np.broadcast_to(background, position.shape)] == 0).all()

    def test_other_dtypes_are_left_alone(self):
        position = _position_maps().astype(np.float32)
        before = position.copy()
        compute_discrete_voxel_indice(position, grid_resolution=8, voxel_resolution=64)
        assert np.array_equal(position, before)

    def test_cell_sum_accumulates_in_float32(self):
        """4,096 pixels at 0.3: an fp16 accumulation saturates long before the total."""
        value = np.float16(0.3)
        position = np.full((1, 1, 3, 64, 64), value, dtype=np.float16)
        out = compute_discrete_voxel_indice(position, grid_resolution=1, voxel_resolution=1001)
        total = np.float16(np.float32(value) * 4096)  # exact in float32, rounded to fp16
        expected = np.round(total / np.float16(4096) * np.float16(1000))
        assert out[0, 0, 0, 0, 0] == int(expected) == 300

    def test_rounds_half_to_even(self):
        position = np.full((1, 1, 3, 4, 4), 0.5, dtype=np.float16)
        assert compute_discrete_voxel_indice(position.copy(), 1, 4)[0, 0, 0, 0, 0] == 2  # 1.5 -> 2
        assert compute_discrete_voxel_indice(position.copy(), 1, 6)[0, 0, 0, 0, 0] == 2  # 2.5 -> 2

    @pytest.mark.parametrize("size,grid_resolution,voxel_resolution", [(64, 8, 64), (64, 4, 32), (128, 16, 128)])
    def test_matches_the_reference(self, reference, size, grid_resolution, voxel_resolution):
        torch = reference.torch
        position = _position_maps(n_views=3, size=size, seed=size)
        expected = reference.modules.compute_discrete_voxel_indice(
            torch.from_numpy(position.copy()), grid_resolution, voxel_resolution
        ).numpy()
        out = compute_discrete_voxel_indice(position.copy(), grid_resolution, voxel_resolution)
        assert np.array_equal(out, expected)


class TestCalcMultiresVoxelIdxs:
    def test_keys_are_the_multiview_sequence_lengths(self):
        out = calc_multires_voxel_idxs(_position_maps(n_views=2, size=64), [8, 4, 2, 1], [64, 32, 16, 8])
        assert list(out) == [2 * 64, 2 * 16, 2 * 4, 2 * 1]
        for (length, entry), resolution in zip(out.items(), [64, 32, 16, 8]):
            assert entry["voxel_resolution"] == resolution
            assert entry["voxel_indices"].shape == (1, length, 3)
            assert entry["voxel_indices"].dtype == mx.int32

    def test_tokens_are_ordered_view_row_column(self):
        """"b n c h w -> b (n h w) c"."""
        position = _position_maps(n_views=2, size=64)
        per_view = compute_discrete_voxel_indice(position.copy(), 8, 64)  # (1, 2, 3, 8, 8)
        out = np.array(calc_multires_voxel_idxs(position.copy(), [8], [64])[128]["voxel_indices"])
        assert np.array_equal(out[0, 64 + 8 * 3 + 5], per_view[0, 1, :, 3, 5])

    def test_coarser_levels_see_the_background_as_zeros(self):
        """What the in-place edit of the first level does to the next ones.

        On fp16 maps (the pipeline's), only the first resolution masks the
        background; the following ones average it in as zeros.
        """
        position = _position_maps(n_views=2, size=64)
        pipeline = calc_multires_voxel_idxs(position.copy(), [8, 4], [64, 32])
        coarse_alone = calc_multires_voxel_idxs(position.copy(), [4], [32])
        zeroed = position.copy()
        zeroed[np.broadcast_to((position == 1).any(axis=2, keepdims=True), position.shape)] = 0
        coarse_on_zeroed = calc_multires_voxel_idxs(zeroed, [4], [32])

        coarse = np.array(pipeline[32]["voxel_indices"])
        assert np.array_equal(coarse, np.array(coarse_on_zeroed[32]["voxel_indices"]))
        assert not np.array_equal(coarse, np.array(coarse_alone[32]["voxel_indices"]))

    @pytest.mark.parametrize("latent_size", [8, 16])
    def test_matches_the_reference(self, reference, latent_size):
        torch = reference.torch
        H = latent_size
        position = _position_maps(n_views=3, size=H * 8, seed=H)
        grid_resolutions = [H, H // 2, H // 4, H // 8]
        voxel_resolutions = [H * 8, H * 4, H * 2, H]
        expected = reference.modules.calc_multires_voxel_idxs(
            torch.from_numpy(position.copy()), grid_resolutions, voxel_resolutions
        )
        out = calc_multires_voxel_idxs(position.copy(), grid_resolutions, voxel_resolutions)
        assert list(out) == list(expected)
        for length in expected:
            assert out[length]["voxel_resolution"] == expected[length]["voxel_resolution"]
            assert np.array_equal(
                np.array(out[length]["voxel_indices"]), expected[length]["voxel_indices"].numpy()
            )
