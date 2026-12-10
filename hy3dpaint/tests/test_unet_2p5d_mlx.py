"""Tests for the 2.5D parts of the paint UNet against the reference code.

``unet/modules_mlx.py`` and ``unet/attn_processor_mlx.py`` port
``hunyuanpaintpbr/unet/modules.py`` and ``attn_processor.py`` class by
class: the attention processors, ``Basic2p5DTransformerBlock``,
``UNet2p5DConditionModel`` and the voxel indices of the multiview RoPE.

Two kinds of tests here:

- without torch (these run in CI): the layout of the attentions, the
  weight initialization of the block, the conditioning and the caches of
  the UNet, and the arithmetic of the voxel indices, on small cases;
- with torch, diffusers and einops installed: the MLX code against the
  reference classes and functions themselves, with random weights.
"""

import os
import sys
import types

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

HY3DPAINT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, HY3DPAINT)

from hunyuanpaintpbr_mlx.unet import modules_mlx  # noqa: E402
from hunyuanpaintpbr_mlx.unet.attn_processor_mlx import (  # noqa: E402
    PoseRoPEAttnProcessor2_0,
    RefAttnProcessor2_0,
    SelfAttnProcessor2_0,
)
from hunyuanpaintpbr_mlx.unet.blocks_mlx import (  # noqa: E402
    Attention,
    AttnProcessor2_0,
    BasicTransformerBlock,
    ResnetBlock2D,
    Transformer2DModel,
)
from hunyuanpaintpbr_mlx.unet.modules_mlx import (  # noqa: E402
    Basic2p5DTransformerBlock,
    UNet2p5DConditionModelMLX,
    _checkpoint_key,
    calc_multires_voxel_idxs,
    compute_discrete_voxel_indice,
)
from hunyuanpaintpbr_mlx.unet.unet_mlx import UNet2DConditionModelMLX  # noqa: E402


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
    """A state-dict key of the reference block as the MLX block names it: the feed-forward only differs."""
    return key.replace("ff.net.0.proj.", "ff.proj_in.").replace("ff.net.2.", "ff.proj_out.")


def _load(module, state_dict):
    module.load_weights([(_mlx_key(k), mx.array(v.numpy())) for k, v in state_dict.items()], strict=True)


def _randomize(module, std=0.15, seed=0):
    """Random values for every parameter: the added attentions start from zero outputs."""
    mx.random.seed(seed)
    module.update(
        nn.utils.tree_map(lambda p: mx.random.normal(p.shape, scale=std), module.parameters())
    )


# ---------------------------------------------------------------------------
# Reference attention
# ---------------------------------------------------------------------------


def _identity_attention(dim, heads):
    """An attention whose weights are all uniform and whose projections are identities."""
    attn = Attention(
        query_dim=dim,
        heads=heads,
        dim_head=dim // heads,
        processor=RefAttnProcessor2_0(query_dim=dim, heads=heads, dim_head=dim // heads),
    )
    eye = mx.eye(dim)
    attn.update(
        {
            "to_q": {"weight": mx.zeros((dim, dim))},  # equal scores: the output is the mean of the values
            "to_k": {"weight": eye},
            "to_v": {"weight": eye},
            "to_out": [{"weight": eye, "bias": mx.zeros((dim,))}, {}],
            "processor": {
                "to_v_mr": {"weight": 10 * eye},
                "to_out_mr": [{"weight": eye, "bias": mx.zeros((dim,))}, {}],
            },
        }
    )
    return attn


def _ref_attention(dim=32, heads=4):
    return Attention(
        query_dim=dim,
        heads=heads,
        dim_head=dim // heads,
        processor=RefAttnProcessor2_0(query_dim=dim, heads=heads, dim_head=dim // heads),
    )


class TestRefAttnProcessor2_0:
    def test_returns_one_output_per_material(self):
        attn = _ref_attention()
        out = attn(mx.random.normal((2, 6, 32)), encoder_hidden_states=mx.random.normal((2, 9, 32)))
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
        attn = _ref_attention()
        attn.set_dtype(mx.float16)
        x = mx.random.normal((1, 6, 32)).astype(mx.float16)
        assert attn(x, encoder_hidden_states=x).dtype == mx.float16

    def test_only_the_other_materials_get_their_own_projections(self):
        """``register_pbr_modules(["v_only", "out"])``: albedo uses the attention's own."""
        names = {name for name, _ in tree_flatten(_ref_attention().processor.parameters())}
        assert names == {"to_v_mr.weight", "to_out_mr.0.weight", "to_out_mr.0.bias"}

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

        attn = Attention(
            query_dim=dim,
            heads=heads,
            dim_head=head_dim,
            processor=RefAttnProcessor2_0(query_dim=dim, heads=heads, dim_head=head_dim),
        )
        _load(attn, ref.state_dict())
        out = attn(mx.array(hidden_states.numpy()), encoder_hidden_states=mx.array(encoder_hidden_states.numpy()))
        assert out.shape == expected.shape == (2, 2, 12, dim)
        assert np.abs(np.array(out) - expected).max() < 1e-4


# ---------------------------------------------------------------------------
# Material-aware self-attention
# ---------------------------------------------------------------------------


def _self_attention(dim=32, heads=4):
    return Attention(
        query_dim=dim,
        heads=heads,
        dim_head=dim // heads,
        processor=SelfAttnProcessor2_0(query_dim=dim, heads=heads, dim_head=dim // heads),
    )


class TestSelfAttnProcessor2_0:
    def test_keeps_the_material_and_view_axes(self):
        attn = _self_attention()
        out = attn(mx.random.normal((3, 2, 4, 6, 32)))  # b n_pbr n l c
        assert out.shape == (3, 2, 4, 6, 32)

    def test_the_other_materials_get_a_full_set_of_projections(self):
        names = {name for name, _ in tree_flatten(_self_attention().processor.parameters())}
        assert names == {
            "to_q_mr.weight", "to_k_mr.weight", "to_v_mr.weight", "to_out_mr.0.weight", "to_out_mr.0.bias",
        }

    def test_each_material_goes_through_its_own_projections(self):
        """Albedo through the attention's projections, mr through the processor's."""
        attn = _self_attention()
        _randomize(attn)
        x = mx.random.normal((2, 2, 3, 5, 32))
        out = attn(x)

        plain = Attention(query_dim=32, heads=4, dim_head=8)
        plain.update({k: attn[k] for k in ("to_q", "to_k", "to_v", "to_out")})
        assert isinstance(plain.processor, AttnProcessor2_0)
        albedo = plain(x[:, 0].reshape(6, 5, 32)).reshape(2, 3, 5, 32)
        assert np.allclose(np.array(out[:, 0]), np.array(albedo), atol=1e-5)

        plain.update({k: attn.processor[f"{k}_mr"] for k in ("to_q", "to_k", "to_v", "to_out")})
        mr = plain(x[:, 1].reshape(6, 5, 32)).reshape(2, 3, 5, 32)
        assert np.allclose(np.array(out[:, 1]), np.array(mr), atol=1e-5)
        assert not np.allclose(np.array(out[:, 1]), np.array(plain(x[:, 0].reshape(6, 5, 32)).reshape(2, 3, 5, 32)))

    def test_views_do_not_see_each_other(self):
        """Every (material, view) sample is its own sequence."""
        attn = _self_attention()
        _randomize(attn)
        x = mx.random.normal((1, 2, 3, 5, 32))
        other = mx.concatenate([x[:, :, :1], mx.random.normal((1, 2, 2, 5, 32))], axis=2)
        assert np.allclose(np.array(attn(x)[:, :, 0]), np.array(attn(other)[:, :, 0]), atol=1e-5)

    def test_keeps_fp16(self):
        attn = _self_attention()
        attn.set_dtype(mx.float16)
        assert attn(mx.random.normal((1, 2, 2, 6, 32)).astype(mx.float16)).dtype == mx.float16

    def test_matches_the_reference_processor(self, reference):
        torch = reference.torch
        from diffusers.models.attention_processor import Attention as TorchAttention

        dim, heads, head_dim = 80, 5, 16
        torch.manual_seed(0)
        processor = reference.attn_processor.SelfAttnProcessor2_0(
            query_dim=dim, heads=heads, dim_head=head_dim, pbr_setting=["albedo", "mr"]
        )
        ref = TorchAttention(query_dim=dim, heads=heads, dim_head=head_dim, out_bias=True, processor=processor)
        for p in ref.parameters():
            torch.nn.init.normal_(p, std=0.2)
        hidden_states = torch.randn(2, 2, 3, 12, dim)
        with torch.no_grad():
            expected = ref(hidden_states).numpy()

        attn = Attention(
            query_dim=dim,
            heads=heads,
            dim_head=head_dim,
            processor=SelfAttnProcessor2_0(query_dim=dim, heads=heads, dim_head=head_dim),
        )
        _load(attn, ref.state_dict())
        out = attn(mx.array(hidden_states.numpy()))
        assert out.shape == expected.shape
        assert np.abs(np.array(out) - expected).max() < 1e-4


# ---------------------------------------------------------------------------
# Multiview attention with the position RoPE
# ---------------------------------------------------------------------------


def _multiview_attention(dim=32, heads=2):
    return Attention(query_dim=dim, heads=heads, dim_head=dim // heads, processor=PoseRoPEAttnProcessor2_0())


class TestPoseRoPEAttnProcessor2_0:
    def test_without_positions_it_is_the_plain_attention(self):
        attn = _multiview_attention()
        _randomize(attn)
        plain = Attention(query_dim=32, heads=2, dim_head=16)
        plain.update(attn.parameters())
        x = mx.random.normal((2, 12, 32))
        assert np.allclose(np.array(attn(x, encoder_hidden_states=x)), np.array(plain(x)), atol=1e-5)

    def test_positions_change_the_output(self):
        attn = _multiview_attention()
        _randomize(attn)
        x = mx.random.normal((2, 12, 32))
        voxel_indices = mx.array(np.random.default_rng(0).integers(0, 16, (1, 12, 3)).astype(np.int32))
        position_indices = {"voxel_indices": voxel_indices, "voxel_resolution": 16}
        out = attn(x, encoder_hidden_states=x, position_indices=position_indices, n_pbrs=2)
        assert out.shape == (2, 12, 32)
        assert not np.allclose(np.array(out), np.array(attn(x, encoder_hidden_states=x)), atol=1e-4)

    def test_the_embedding_is_cached_by_head_dim(self):
        """The reference stores it in the dictionary it was given, for the next steps and layers."""
        attn = _multiview_attention()
        x = mx.random.normal((2, 12, 32))
        position_indices = {"voxel_indices": mx.zeros((1, 12, 3), dtype=mx.int32), "voxel_resolution": 16}
        attn(x, encoder_hidden_states=x, position_indices=position_indices, n_pbrs=2)
        cos, sin = position_indices[16]
        assert cos.shape == sin.shape == (2, 12, 16)  # (b n_pbrs) l head_dim
        assert cos.dtype == sin.dtype == mx.float32

        position_indices[16] = (2 * cos, sin)  # a cached value is used as it is
        doubled = attn(x, encoder_hidden_states=x, position_indices=position_indices, n_pbrs=2)
        del position_indices[16]
        assert not np.allclose(
            np.array(doubled),
            np.array(attn(x, encoder_hidden_states=x, position_indices=position_indices, n_pbrs=2)),
            atol=1e-4,
        )

    def test_keeps_fp16(self):
        attn = _multiview_attention()
        attn.set_dtype(mx.float16)
        x = mx.random.normal((2, 12, 32)).astype(mx.float16)
        position_indices = {"voxel_indices": mx.zeros((1, 12, 3), dtype=mx.int32), "voxel_resolution": 16}
        out = attn(x, encoder_hidden_states=x, position_indices=position_indices, n_pbrs=2)
        assert out.dtype == mx.float16

    def test_matches_the_reference_processor(self, reference):
        torch = reference.torch
        from diffusers.models.attention_processor import Attention as TorchAttention

        dim, heads, head_dim, tokens = 80, 5, 16, 24
        torch.manual_seed(0)
        ref = TorchAttention(
            query_dim=dim,
            heads=heads,
            dim_head=head_dim,
            out_bias=True,
            processor=reference.attn_processor.PoseRoPEAttnProcessor2_0(),
        )
        for p in ref.parameters():
            torch.nn.init.normal_(p, std=0.2)
        hidden_states = torch.randn(4, tokens, dim)  # (b n_pbrs) = 2 * 2
        voxel_indices = torch.randint(0, 32, (2, tokens, 3))
        with torch.no_grad():
            expected = ref(
                hidden_states,
                encoder_hidden_states=hidden_states,
                position_indices={"voxel_indices": voxel_indices, "voxel_resolution": 32},
                n_pbrs=2,
            ).numpy()

        attn = Attention(query_dim=dim, heads=heads, dim_head=head_dim, processor=PoseRoPEAttnProcessor2_0())
        _load(attn, ref.state_dict())
        x = mx.array(hidden_states.numpy())
        out = attn(
            x,
            encoder_hidden_states=x,
            position_indices={"voxel_indices": mx.array(voxel_indices.numpy()), "voxel_resolution": 32},
            n_pbrs=2,
        )
        assert np.abs(np.array(out) - expected).max() < 1e-4


# ---------------------------------------------------------------------------
# The whole 2.5D transformer block
# ---------------------------------------------------------------------------


def _block(dim=32, heads=2, cross_dim=24, **flags):
    """A 2.5D block around a plain one; every 2.5D attention is on unless a flag says otherwise."""
    flags = {"use_ma": True, "use_ra": True, "use_mda": True, "use_dino": True, **flags}
    pbr_setting = ["albedo", "mr"] if flags["use_mda"] or flags["use_ra"] else None
    plain = BasicTransformerBlock(dim, heads, dim // heads, cross_attention_dim=cross_dim)
    return Basic2p5DTransformerBlock(plain, "layer", pbr_setting=pbr_setting, **flags)


def _block_inputs(dim=32, cross_dim=24, batch=1, n_pbr=2, n_views=3, tokens=16, seed=0):
    rng = np.random.default_rng(seed)
    normal = lambda *shape: mx.array(rng.standard_normal(shape).astype(np.float32))  # noqa: E731
    hidden_states = normal(batch * n_pbr * n_views, tokens, dim)
    encoder_hidden_states = normal(batch * n_pbr * n_views, 7, cross_dim)
    cross_attention_kwargs = {
        "mode": "r",
        "num_in_batch": n_views,
        "dino_hidden_states": normal(batch, 9, cross_dim),
        "condition_embed_dict": {"layer": normal(batch, 11, dim)},
        "mva_scale": 1.0,
        "ref_scale": mx.ones((batch,)),
        "position_voxel_indices": {
            n_views * tokens: {
                "voxel_indices": mx.array(rng.integers(0, 32, (batch, n_views * tokens, 3)).astype(np.int32)),
                "voxel_resolution": 32,
            }
        },
    }
    return hidden_states, encoder_hidden_states, cross_attention_kwargs


class TestBasic2p5DTransformerBlock:
    def test_wraps_the_block_and_delegates_to_it(self):
        block = _block()
        plain = block.transformer
        assert block.attn1 is plain.attn1 and block.norm3 is plain.norm3 and block.ff is plain.ff
        assert block.norm_type == "layer_norm" and block.dim == 32 and block.num_attention_heads == 2
        with pytest.raises(AttributeError):
            block.no_such_attribute

    def test_processors_are_the_reference_ones(self):
        block = _block()
        assert isinstance(block.attn1.processor, SelfAttnProcessor2_0)
        assert isinstance(block.attn_multiview.processor, PoseRoPEAttnProcessor2_0)
        assert isinstance(block.attn_refview.processor, RefAttnProcessor2_0)
        assert isinstance(block.attn_dino.processor, AttnProcessor2_0)
        assert isinstance(block.attn2.processor, AttnProcessor2_0)
        assert block.attn_dino.cross_attention_dim == 24

    def test_flags_choose_the_attentions(self):
        """The dual-stream UNet wraps its blocks with every flag off."""
        block = _block(use_ma=False, use_ra=False, use_mda=False, use_dino=False)
        assert isinstance(block.attn1.processor, AttnProcessor2_0)
        for name in ("attn_multiview", "attn_refview", "attn_dino"):
            assert name not in block
        assert block.pbr_setting is None

    def test_parameter_names_are_the_reference_ones(self):
        names = {name for name, _ in tree_flatten(_block().parameters())}
        assert "pbr_setting" not in " ".join(names)
        for name in (
            "transformer.attn1.to_q.weight",
            "transformer.attn1.to_out.0.bias",
            "transformer.attn1.processor.to_q_mr.weight",
            "transformer.attn1.processor.to_out_mr.0.weight",
            "transformer.attn2.to_k.weight",
            "transformer.norm1.weight",
            "attn_multiview.to_out.0.weight",
            "attn_refview.to_v.weight",
            "attn_refview.processor.to_v_mr.weight",
            "attn_refview.processor.to_out_mr.0.bias",
            "attn_dino.to_k.weight",
        ):
            assert name in names, name
        assert not any(name.startswith(("attn1.", "attn2.", "norm1.", "ff.")) for name in names)

    def test_initial_weights_are_copies_of_the_block_with_zero_outputs(self):
        """``_initialize_attn_weights``."""
        block = _block()
        same = lambda a, b: mx.array_equal(a, b).item()  # noqa: E731
        zero = lambda a: not mx.any(a != 0).item()  # noqa: E731
        attn1, attn2 = block.attn1, block.attn2

        for name in ("to_q", "to_k", "to_v"):
            assert same(attn1.processor[f"{name}_mr"].weight, attn1[name].weight)
            assert same(block.attn_multiview[name].weight, attn1[name].weight)
            assert same(block.attn_refview[name].weight, attn1[name].weight)
            assert same(block.attn_dino[name].weight, attn2[name].weight)
        assert same(attn1.processor.to_out_mr[0].weight, attn1.to_out[0].weight)
        assert same(attn1.processor.to_out_mr[0].bias, attn1.to_out[0].bias)
        # The reference initializes the mr values of the reference attention from to_q.
        assert same(block.attn_refview.processor.to_v_mr.weight, block.attn_refview.to_q.weight)
        for to_out in (
            block.attn_multiview.to_out,
            block.attn_refview.to_out,
            block.attn_refview.processor.to_out_mr,
            block.attn_dino.to_out,
        ):
            assert zero(to_out[0].weight) and zero(to_out[0].bias)
        assert not zero(attn1.to_out[0].weight)

    def test_a_new_block_computes_what_the_plain_block_computes(self):
        """Zero outputs for the added attentions, and mr projections copied from albedo."""
        block = _block()
        hidden_states, encoder_hidden_states, cross_attention_kwargs = _block_inputs()
        out = block(
            hidden_states, encoder_hidden_states=encoder_hidden_states, cross_attention_kwargs=cross_attention_kwargs
        )
        plain = BasicTransformerBlock(32, 2, 16, cross_attention_dim=24)
        plain.load_weights(
            [(k, v) for k, v in tree_flatten(block.transformer.parameters()) if "processor" not in k], strict=True
        )
        expected = plain(hidden_states, encoder_hidden_states=encoder_hidden_states)
        assert np.allclose(np.array(out), np.array(expected), atol=1e-5)

    def test_every_attention_contributes(self):
        block = _block()
        _randomize(block)
        hidden_states, encoder_hidden_states, cross_attention_kwargs = _block_inputs()
        run = lambda **changes: np.array(  # noqa: E731
            block(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs={**cross_attention_kwargs, **changes},
            )
        )
        out = run()
        assert not np.allclose(out, run(mva_scale=0.0), atol=1e-4)
        assert not np.allclose(out, run(ref_scale=mx.zeros((1,))), atol=1e-4)
        assert not np.allclose(out, run(dino_hidden_states=0 * cross_attention_kwargs["dino_hidden_states"]), atol=1e-4)
        assert not np.allclose(out, run(position_voxel_indices=None), atol=1e-4)

    def test_the_reference_scale_is_per_batch(self):
        """Classifier-free guidance: [0, 1, 1] turns the reference attention off for the first batch."""
        block = _block()
        _randomize(block)
        hidden_states, encoder_hidden_states, cross_attention_kwargs = _block_inputs(batch=3)
        run = lambda ref_scale: np.array(  # noqa: E731
            block(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs={**cross_attention_kwargs, "ref_scale": ref_scale},
            )
        )
        mixed, off, on = run(mx.array([0.0, 1.0, 1.0])), run(mx.zeros((3,))), run(mx.ones((3,)))
        per_batch = 2 * 3  # n_pbr * n_views samples
        assert np.allclose(mixed[:per_batch], off[:per_batch], atol=1e-5)
        assert np.allclose(mixed[per_batch:], on[per_batch:], atol=1e-5)
        assert not np.allclose(off, on, atol=1e-4)

    def test_write_mode_stores_the_normed_tokens_of_all_views(self):
        """Mode "w": ``condition_embed_dict[layer_name]``, "(b n) l c -> b (n l) c"."""
        block = _block(use_ma=False, use_ra=False, use_mda=False, use_dino=False)
        hidden_states = mx.random.normal((2 * 3, 16, 32))
        condition_embed_dict = {}
        block(
            hidden_states,
            encoder_hidden_states=mx.random.normal((6, 7, 24)),
            cross_attention_kwargs={"mode": "w", "num_in_batch": 3, "condition_embed_dict": condition_embed_dict},
        )
        assert list(condition_embed_dict) == ["layer"]
        expected = block.norm1(hidden_states).reshape(2, 3 * 16, 32)
        assert np.allclose(np.array(condition_embed_dict["layer"]), np.array(expected), atol=1e-6)

    def test_keeps_fp16(self):
        block = _block()
        _randomize(block)
        block.set_dtype(mx.float16)
        hidden_states, encoder_hidden_states, cross_attention_kwargs = _block_inputs(batch=3)
        half = lambda a: a.astype(mx.float16)  # noqa: E731
        cross_attention_kwargs.update(
            dino_hidden_states=half(cross_attention_kwargs["dino_hidden_states"]),
            condition_embed_dict={"layer": half(cross_attention_kwargs["condition_embed_dict"]["layer"])},
            ref_scale=mx.array([0.0, 1.0, 1.0]).astype(mx.float16),
        )
        out = block(
            half(hidden_states),
            encoder_hidden_states=half(encoder_hidden_states),
            cross_attention_kwargs=cross_attention_kwargs,
        )
        assert out.dtype == mx.float16

    def test_other_norm_types_are_not_ported(self):
        block = _block()
        block.transformer.norm_type = "ada_norm"
        hidden_states, encoder_hidden_states, cross_attention_kwargs = _block_inputs()
        with pytest.raises(ValueError, match="Incorrect norm"):
            block(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                cross_attention_kwargs=cross_attention_kwargs,
            )

    @pytest.mark.parametrize("ref_scale", [[1.0], [0.0], [0.0, 1.0, 1.0]])
    def test_matches_the_reference_block(self, reference, ref_scale):
        """MDA, reference, multiview (RoPE), text and DINO attention, in mode "r"."""
        torch = reference.torch
        from diffusers.models.attention import BasicTransformerBlock as TorchBlock

        dim, heads, head_dim, cross_dim = 80, 5, 16, 24
        batch, n_pbr, n_views, tokens = len(ref_scale), 2, 3, 16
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

        hidden_states = torch.randn(batch * n_pbr * n_views, tokens, dim)
        encoder_hidden_states = torch.randn(batch * n_pbr * n_views, 7, cross_dim)
        condition_embed = torch.randn(batch, 11, dim)
        dino_hidden_states = torch.randn(batch, 9, cross_dim)
        voxel_indices = torch.randint(0, 32, (batch, n_views * tokens, 3))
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
                    "ref_scale": torch.as_tensor(ref_scale),
                    "position_voxel_indices": {
                        n_views * tokens: {"voxel_indices": voxel_indices, "voxel_resolution": 32}
                    },
                },
            ).numpy()

        block = Basic2p5DTransformerBlock(
            BasicTransformerBlock(dim, heads, head_dim, cross_attention_dim=cross_dim),
            "layer",
            use_ma=True,
            use_ra=True,
            use_mda=True,
            use_dino=True,
            pbr_setting=["albedo", "mr"],
        )
        _load(block, ref.state_dict())
        out = block(
            mx.array(hidden_states.numpy()),
            encoder_hidden_states=mx.array(encoder_hidden_states.numpy()),
            cross_attention_kwargs={
                "mode": "r",
                "num_in_batch": n_views,
                "dino_hidden_states": mx.array(dino_hidden_states.numpy()),
                "condition_embed_dict": {"layer": mx.array(condition_embed.numpy())},
                "mva_scale": 1.0,
                "ref_scale": mx.array(ref_scale),
                "position_voxel_indices": {
                    n_views * tokens: {"voxel_indices": mx.array(voxel_indices.numpy()), "voxel_resolution": 32}
                },
            },
        )

        assert np.abs(np.array(out) - expected).max() < 2e-4 * np.abs(expected).max()

    def test_initial_weights_match_the_reference_block(self, reference):
        """Same parameter names, and the same copies and zeros after ``_initialize_attn_weights``."""
        torch = reference.torch
        from diffusers.models.attention import BasicTransformerBlock as TorchBlock

        torch.manual_seed(2)
        plain = TorchBlock(80, 5, 16, cross_attention_dim=24)
        ref = reference.modules.Basic2p5DTransformerBlock(plain, "layer", pbr_setting=["albedo", "mr"])
        plain_state = {f"transformer.{k}": v.clone() for k, v in plain.state_dict().items()}

        block = Basic2p5DTransformerBlock(
            BasicTransformerBlock(80, 5, 16, cross_attention_dim=24), "layer", pbr_setting=["albedo", "mr"]
        )
        # Start from the weights of the plain reference block, then initialize as the reference does.
        block.load_weights(
            [(_mlx_key(k), mx.array(v.numpy())) for k, v in plain_state.items() if "processor" not in k],
            strict=False,
        )
        block._initialize_attn_weights()
        ours = dict(tree_flatten(block.parameters()))
        theirs = {_mlx_key(k): v.numpy() for k, v in ref.state_dict().items()}
        assert set(ours) == set(theirs)
        for name, value in theirs.items():
            assert np.array_equal(np.array(ours[name]), value), name


# ---------------------------------------------------------------------------
# The 2.5D UNet
# ---------------------------------------------------------------------------


def _tiny_unet_2p5d(seed=0):
    """A two-level UNet with the 12 input channels of the checkpoint."""
    mx.random.seed(seed)
    unet = UNet2DConditionModelMLX(
        in_channels=4,
        out_channels=4,
        block_out_channels=(32, 64),
        cross_attention_dim=1024,
        attention_head_dim=(2, 4),
        layers_per_block=1,
        sample_size=8,
    )
    model = UNet2p5DConditionModelMLX(unet)
    model.unet.conv_in = nn.Conv2d(12, 32, 3, padding=1)
    return model


def _unet_inputs(batch=3, n_views=2, size=8, dtype=mx.float32, seed=0):
    rng = np.random.default_rng(seed)
    normal = lambda *shape: mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)  # noqa: E731
    position_maps = _position_maps(n_views=n_views, size=size * 8).transpose(0, 1, 3, 4, 2)  # channels-last
    sample = normal(batch, 2, n_views, size, size, 4)
    encoder_hidden_states = normal(batch, 2, 77, 1024)
    cached_condition = dict(
        embeds_normal=normal(batch, n_views, size, size, 4),
        embeds_position=normal(batch, n_views, size, size, 4),
        ref_latents=normal(batch, 1, size, size, 4),
        dino_hidden_states=normal(batch, 5, 1536),
        # fp16 whatever the model dtype, as the pipeline makes them.
        position_maps=mx.array(np.tile(position_maps, (batch, 1, 1, 1, 1))),
        ref_scale=mx.array([0.0, 1.0, 1.0][:batch]).astype(dtype),
        cache={},
    )
    return sample, encoder_hidden_states, cached_condition


LAYER_NAMES = ["down_0_0_0", "mid_0_0", "up_1_0_0", "up_1_1_0"]


class TestUNet2p5DConditionModel:
    def test_every_transformer_block_is_wrapped_and_named(self):
        model = _tiny_unet_2p5d()

        def blocks(unet):
            for parent in (*unet.down_blocks, unet.mid_block, *unet.up_blocks):
                for attention in getattr(parent, "attentions", []):
                    yield from attention.transformer_blocks

        main, dual = list(blocks(model.unet)), list(blocks(model.unet_dual))
        assert [b.layer_name for b in main] == [b.layer_name for b in dual] == LAYER_NAMES
        for block in main:
            assert isinstance(block, Basic2p5DTransformerBlock)
            assert block.use_ma and block.use_ra and block.use_mda and block.use_dino
            assert block.pbr_setting == ["albedo", "mr"]
        for block in dual:
            assert isinstance(block, Basic2p5DTransformerBlock)
            assert not (block.use_ma or block.use_ra or block.use_mda or block.use_dino)
            assert block.pbr_setting is None

    def test_settings_are_the_reference_ones(self):
        model = _tiny_unet_2p5d()
        for flag in ("use_ma", "use_ra", "use_mda", "use_dino", "use_position_rope", "use_learned_text_clip",
                     "use_dual_stream"):
            assert getattr(model, flag) is True, flag
        assert model.pbr_setting == ["albedo", "mr"] and model.pbr_token_channels == 77

    def test_conditions_live_on_the_main_unet(self):
        """``init_condition``: learned text embeddings and the DINO projection."""
        model = _tiny_unet_2p5d()
        names = {name for name, _ in tree_flatten(model.parameters())}
        for token in ("albedo", "mr", "ref"):
            assert f"unet.learned_text_clip_{token}" in names
            assert getattr(model.unet, f"learned_text_clip_{token}").shape == (77, 1024)
        assert "unet.image_proj_model_dino.proj.weight" in names
        assert model.unet.image_proj_model_dino.proj.weight.shape == (4 * 1024, 1536)
        assert not any("learned_text_clip" in name or "image_proj" in name for name in names if "unet_dual" in name)
        assert not any("pbr_setting" in name for name in names)

    def test_delegates_to_the_main_unet(self):
        model = _tiny_unet_2p5d()
        assert model.config is model.unet.config and model.config.in_channels == 4
        assert model.dtype == mx.float32
        assert model.learned_text_clip_ref is model.unet.learned_text_clip_ref
        assert model.conv_in.weight.shape == (32, 3, 3, 12)
        with pytest.raises(AttributeError):
            model.no_such_attribute

    def test_the_dual_unet_is_a_copy_made_before_the_2p5d_attentions(self):
        model = _tiny_unet_2p5d()
        main = dict(tree_flatten(model.unet.parameters()))
        dual = dict(tree_flatten(model.unet_dual.parameters()))
        assert model.unet_dual.conv_in.weight.shape == (32, 3, 3, 4)
        assert set(dual) < set(main)
        name = "down_blocks.0.attentions.0.transformer_blocks.0.transformer.attn1.to_q.weight"
        assert mx.array_equal(dual[name], main[name]).item()
        assert not any("attn_multiview" in k or "attn_refview" in k or "attn_dino" in k or "processor" in k for k in dual)

    def test_forward_returns_one_prediction_per_sample(self):
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        out = model(sample, 500, encoder_hidden_states, **cached_condition)
        assert isinstance(out, tuple) and len(out) == 1
        assert out[0].shape == (3 * 2 * 2, 8, 8, 4)
        assert not mx.any(mx.isnan(out[0])).item()

    def test_forward_fills_the_cache(self):
        """Voxel indices, projected DINO states and reference features are computed once."""
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        model(sample, 500, encoder_hidden_states, **cached_condition)
        cache = cached_condition["cache"]
        assert set(cache) == {"position_voxel_indices", "dino_hidden_states_proj", "condition_embed_dict"}

        assert cache["dino_hidden_states_proj"].shape == (3, 5 * 4, 1024)
        expected = model.unet.image_proj_model_dino(cached_condition["dino_hidden_states"])
        assert mx.array_equal(cache["dino_hidden_states_proj"], expected).item()

        assert list(cache["condition_embed_dict"]) == LAYER_NAMES
        assert cache["condition_embed_dict"]["down_0_0_0"].shape == (3, 64, 32)  # b (n_ref l) c
        assert cache["condition_embed_dict"]["mid_0_0"].shape == (3, 16, 64)

        H, n_views = 8, 2
        # The four resolutions share one fp16 channels-first copy of the maps, edited by the first.
        position_maps = np.array(cached_condition["position_maps"]).transpose(0, 1, 4, 2, 3)
        assert position_maps.dtype == np.float16
        reference = calc_multires_voxel_idxs(position_maps, [H, H // 2, H // 4, H // 8], [H * 8, H * 4, H * 2, H])
        seen = cache["position_voxel_indices"]
        assert [k for k in seen if isinstance(k, int)] == [n_views * g * g for g in (H, H // 2, H // 4, H // 8)]
        for length in reference:
            assert seen[length]["voxel_resolution"] == reference[length]["voxel_resolution"]
            assert mx.array_equal(seen[length]["voxel_indices"], reference[length]["voxel_indices"]).item()
        # The multiview attentions left their rotary embeddings next to the indices they used.
        assert 16 in seen[n_views * H * H] and 16 in seen[n_views * H * H // 4]

    def test_the_cached_conditions_are_reused(self, monkeypatch):
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        first = model(sample, 500, encoder_hidden_states, **cached_condition)[0]
        mx.eval(first)

        def fail(*args, **kwargs):
            raise AssertionError("recomputed a cached condition")

        unet_call = UNet2DConditionModelMLX.__call__

        def main_unet_only(self, *args, **kwargs):
            assert self is model.unet, "ran the reference pass again"
            return unet_call(self, *args, **kwargs)

        monkeypatch.setattr(modules_mlx, "calc_multires_voxel_idxs", fail)
        monkeypatch.setattr(modules_mlx.ImageProjModel, "__call__", fail)
        monkeypatch.setattr(UNet2DConditionModelMLX, "__call__", main_unet_only)
        again = model(sample, 500, encoder_hidden_states, **cached_condition)[0]
        assert mx.array_equal(again, first).item()

    def test_a_call_without_cache_computes_the_conditions(self):
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        with_cache = model(sample, 500, encoder_hidden_states, **cached_condition)[0]
        del cached_condition["cache"]
        assert mx.allclose(model(sample, 500, encoder_hidden_states, **cached_condition)[0], with_cache).item()

    def test_the_position_maps_of_the_caller_are_not_edited(self):
        """The voxel indices zero the background of their own copy."""
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        before = np.array(cached_condition["position_maps"])
        assert (before == 1).any()
        model(sample, 500, encoder_hidden_states, **cached_condition)
        assert np.array_equal(np.array(cached_condition["position_maps"]), before)

    def test_reference_latents_go_through_the_dual_unet_at_timestep_zero(self, monkeypatch):
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        calls = []
        dual_call = UNet2DConditionModelMLX.__call__

        def record(self, sample, timestep, *args, **kwargs):
            calls.append((self, sample, timestep, kwargs))
            return dual_call(self, sample, timestep, *args, **kwargs)

        monkeypatch.setattr(UNet2DConditionModelMLX, "__call__", record)
        model(sample, 500, encoder_hidden_states, **cached_condition)
        (ref_unet, ref_sample, ref_timestep, ref_kwargs), (main_unet, main_sample, main_timestep, main_kwargs) = calls

        assert ref_unet is model.unet_dual and ref_timestep == 0
        assert mx.array_equal(ref_sample, cached_condition["ref_latents"].reshape(3, 8, 8, 4)).item()
        text_ref = ref_kwargs["encoder_hidden_states"]
        assert text_ref.shape == (3, 77, 1024)
        assert mx.array_equal(text_ref[1], model.unet.learned_text_clip_ref).item()
        assert ref_kwargs["cross_attention_kwargs"]["mode"] == "w"
        assert ref_kwargs["cross_attention_kwargs"]["num_in_batch"] == 1

        assert main_unet is model.unet and main_timestep == 500
        # [latents, normal embeddings, position embeddings] on the channel axis, per material.
        assert main_sample.shape == (12, 8, 8, 12)
        flat = lambda a: a.reshape(-1, *a.shape[2:])  # noqa: E731
        assert mx.array_equal(main_sample[..., :4], sample.reshape(12, 8, 8, 4)).item()
        normal = cached_condition["embeds_normal"]
        assert mx.array_equal(main_sample[..., 4:8].reshape(3, 2, 2, 8, 8, 4)[:, 1], normal).item()
        assert mx.array_equal(main_sample[2:4, ..., 8:], flat(cached_condition["embeds_position"])[:2]).item()
        kwargs = main_kwargs["cross_attention_kwargs"]
        assert kwargs["mode"] == "r" and kwargs["num_in_batch"] == 2 and kwargs["mva_scale"] == 1.0
        assert kwargs["ref_scale"] is cached_condition["ref_scale"]
        assert set(kwargs) == {
            "mode", "num_in_batch", "dino_hidden_states", "condition_embed_dict", "mva_scale", "ref_scale",
            "position_voxel_indices",
        }

    def test_text_embeddings_are_repeated_over_the_views(self, monkeypatch):
        """"b n_pbr l c" -> one row per (batch, material, view) sample, in that order."""
        model = _tiny_unet_2p5d()
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        seen = []
        main_call = UNet2DConditionModelMLX.__call__
        monkeypatch.setattr(
            UNet2DConditionModelMLX,
            "__call__",
            lambda self, sample, timestep, *args, **kwargs: seen.append((args, kwargs))
            or main_call(self, sample, timestep, *args, **kwargs),
        )
        model(sample, 500, encoder_hidden_states, **cached_condition)
        (text,) = seen[1][0]
        assert text.shape == (12, 77, 1024)
        for batch in range(3):
            for material in range(2):
                for view in range(2):
                    row = text[batch * 4 + material * 2 + view]
                    assert mx.array_equal(row, encoder_hidden_states[batch, material]).item()

    def test_the_reference_scale_reaches_the_guidance_batches(self):
        """ref_scale [0, 1, 1]: the first batch does not depend on the reference latents."""
        model = _tiny_unet_2p5d()
        _randomize(model, std=0.05)
        sample, encoder_hidden_states, cached_condition = _unet_inputs()
        out = model(sample, 500, encoder_hidden_states, **cached_condition)[0]
        other = dict(cached_condition, ref_latents=-cached_condition["ref_latents"], cache={})
        changed = model(sample, 500, encoder_hidden_states, **other)[0]
        difference = np.abs(np.array(changed - out)).reshape(3, -1).max(axis=1)
        assert difference[0] == 0
        assert difference[1] > 0 and difference[2] > 0

    def test_keeps_fp16(self):
        """Every array the forward makes stays in the dtype of the model."""
        model = _tiny_unet_2p5d()
        model.set_dtype(mx.float16)
        assert model.dtype == mx.float16
        sample, encoder_hidden_states, cached_condition = _unet_inputs(dtype=mx.float16)
        out = model(sample, 500, encoder_hidden_states, **cached_condition)[0]
        cache = cached_condition["cache"]
        assert out.dtype == mx.float16
        assert cache["dino_hidden_states_proj"].dtype == mx.float16
        assert all(v.dtype == mx.float16 for v in cache["condition_embed_dict"].values())


class TestCheckpointKey:
    """The converted checkpoint flattens the wrapped block and the ``[Linear, Dropout]`` outputs."""

    @pytest.mark.parametrize(
        "key,expected",
        [
            (
                "unet.down_blocks.0.attentions.1.transformer_blocks.0.attn1.to_q.weight",
                "unet.down_blocks.0.attentions.1.transformer_blocks.0.transformer.attn1.to_q.weight",
            ),
            (
                "unet.mid_block.attentions.0.transformer_blocks.0.attn1.to_out.bias",
                "unet.mid_block.attentions.0.transformer_blocks.0.transformer.attn1.to_out.0.bias",
            ),
            (
                "unet.up_blocks.1.attentions.2.transformer_blocks.0.attn1.processor.to_out_mr.weight",
                "unet.up_blocks.1.attentions.2.transformer_blocks.0.transformer.attn1.processor.to_out_mr.0.weight",
            ),
            (
                "unet.up_blocks.1.attentions.2.transformer_blocks.0.attn_refview.processor.to_v_mr.weight",
                "unet.up_blocks.1.attentions.2.transformer_blocks.0.attn_refview.processor.to_v_mr.weight",
            ),
            (
                "unet.up_blocks.3.attentions.0.transformer_blocks.0.attn_multiview.to_out.weight",
                "unet.up_blocks.3.attentions.0.transformer_blocks.0.attn_multiview.to_out.0.weight",
            ),
            (
                "unet_dual.down_blocks.2.attentions.0.transformer_blocks.0.ff.proj_out.bias",
                "unet_dual.down_blocks.2.attentions.0.transformer_blocks.0.transformer.ff.proj_out.bias",
            ),
            ("unet.down_blocks.0.attentions.0.proj_out.weight", "unet.down_blocks.0.attentions.0.proj_out.weight"),
            ("unet.learned_text_clip_ref", "unet.learned_text_clip_ref"),
            ("unet.image_proj_model_dino.proj.weight", "unet.image_proj_model_dino.proj.weight"),
            ("unet.conv_out.bias", "unet.conv_out.bias"),
        ],
    )
    def test_names(self, key, expected):
        assert _checkpoint_key(key) == expected

    def test_covers_the_parameters_of_the_full_model(self):
        """Building the checkpoint-size model is lazy: no weight is allocated."""
        model = UNet2p5DConditionModelMLX(UNet2DConditionModelMLX())
        names = [name for name, _ in tree_flatten(model.parameters())]
        # 1061 arrays for the 2.5D UNet and 686 for the dual one in paint_unet.safetensors.
        assert sum(name.startswith("unet.") for name in names) == 1061
        assert sum(name.startswith("unet_dual.") for name in names) == 686

        def converted(name):
            name = name.replace(".transformer.", ".")
            return name.replace(".to_out.0.", ".to_out.").replace(".to_out_mr.0.", ".to_out_mr.")

        assert {_checkpoint_key(converted(name)) for name in names} == set(names)
        assert len({converted(name) for name in names}) == len(names)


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
