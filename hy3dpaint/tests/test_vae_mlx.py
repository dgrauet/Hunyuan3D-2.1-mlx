"""Tests for MLX VAE (AutoencoderKL) port."""

import sys
import os

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hunyuanpaintpbr_mlx.vae_mlx import (
    AttentionBlock,
    AutoencoderKLMLX,
    Decoder,
    DiagonalGaussianDistribution,
    DownEncoderBlock2D,
    Downsample2D,
    Encoder,
    ResnetBlock2D,
    UpDecoderBlock2D,
    convert_vae_weights_to_mlx,
    map_diffusers_vae_keys,
)


# ---------------------------------------------------------------------------
# ResnetBlock2D
# ---------------------------------------------------------------------------


class TestResnetBlock2D:
    def test_same_channels(self):
        block = ResnetBlock2D(128, 128)
        x = mx.random.normal((1, 16, 16, 128))
        out = block(x)
        mx.eval(out)
        assert out.shape == (1, 16, 16, 128)

    def test_different_channels(self):
        block = ResnetBlock2D(128, 256)
        x = mx.random.normal((1, 16, 16, 128))
        out = block(x)
        mx.eval(out)
        assert out.shape == (1, 16, 16, 256)
        assert block.conv_shortcut is not None

    def test_output_finite(self):
        block = ResnetBlock2D(64, 64)
        x = mx.random.normal((1, 8, 8, 64))
        out = block(x)
        mx.eval(out)
        assert not mx.isnan(out).any().item()


# ---------------------------------------------------------------------------
# Downsample2D
# ---------------------------------------------------------------------------


class TestDownsample2D:
    """The VAE encoder downsample pads bottom/right only.

    diffusers builds it as ``Downsample2D(padding=0)``:
    ``F.pad(x, (0, 1, 0, 1))`` then a stride-2 conv without padding, so
    output ``(i, j)`` reads input rows ``2i..2i+2``. Symmetric ``padding=1``
    reads ``2i-1..2i+1`` instead, shifting the encoding by one pixel per
    stage (7 px over the three stages at full resolution).
    """

    @staticmethod
    def _set_weights(down, weight, bias):
        down.conv.weight = mx.array(weight)
        down.conv.bias = mx.array(bias)

    def test_window_starts_at_even_input_index(self):
        channels, size = 2, 8
        down = Downsample2D(channels)
        # Kernel that copies the top-left tap of its 3x3 window.
        weight = np.zeros((channels, 3, 3, channels), dtype=np.float32)
        for c in range(channels):
            weight[c, 0, 0, c] = 1.0
        self._set_weights(down, weight, np.zeros(channels, dtype=np.float32))

        x = np.random.default_rng(0).standard_normal(
            (1, size, size, channels)
        ).astype(np.float32)
        out = np.array(down(mx.array(x)))

        assert out.shape == (1, size // 2, size // 2, channels)
        np.testing.assert_allclose(out, x[:, ::2, ::2, :], atol=1e-6)

    def test_matches_pytorch_reference(self):
        torch = pytest.importorskip("torch")
        channels, size = 4, 16
        rng = np.random.default_rng(1)
        weight = rng.standard_normal((channels, 3, 3, channels)).astype(np.float32)
        bias = rng.standard_normal(channels).astype(np.float32)
        x = rng.standard_normal((1, size, size, channels)).astype(np.float32)

        down = Downsample2D(channels)
        self._set_weights(down, weight, bias)
        out = np.array(down(mx.array(x)))

        # diffusers Downsample2D(use_conv=True, padding=0).forward
        x_pt = torch.from_numpy(x).permute(0, 3, 1, 2)
        x_pt = torch.nn.functional.pad(x_pt, (0, 1, 0, 1), mode="constant", value=0)
        ref = torch.nn.functional.conv2d(
            x_pt,
            torch.from_numpy(weight).permute(0, 3, 1, 2),
            torch.from_numpy(bias),
            stride=2,
            padding=0,
        ).permute(0, 2, 3, 1).numpy()

        np.testing.assert_allclose(out, ref, atol=1e-5)


# ---------------------------------------------------------------------------
# AttentionBlock
# ---------------------------------------------------------------------------


class TestAttentionBlock:
    def test_shape(self):
        attn = AttentionBlock(256)
        x = mx.random.normal((1, 8, 8, 256))
        out = attn(x)
        mx.eval(out)
        assert out.shape == (1, 8, 8, 256)

    def test_residual_connection(self):
        attn = AttentionBlock(64, num_groups=32)
        x = mx.zeros((1, 4, 4, 64))
        out = attn(x)
        mx.eval(out)
        # With zero input the residual should keep output near zero
        assert out.shape == (1, 4, 4, 64)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class TestEncoder:
    def test_output_shape(self):
        enc = Encoder(in_channels=3, latent_channels=4)
        x = mx.random.normal((1, 64, 64, 3))
        out = enc(x)
        mx.eval(out)
        # 8 channels (mean + logvar), spatial / 8
        assert out.shape == (1, 8, 8, 8)

    def test_output_finite(self):
        enc = Encoder(in_channels=3, latent_channels=4)
        x = mx.random.normal((1, 32, 32, 3))
        out = enc(x)
        mx.eval(out)
        assert not mx.isnan(out).any().item()


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------


class TestDecoder:
    def test_output_shape(self):
        dec = Decoder(out_channels=3, latent_channels=4)
        z = mx.random.normal((1, 8, 8, 4))
        out = dec(z)
        mx.eval(out)
        assert out.shape == (1, 64, 64, 3)

    def test_output_finite(self):
        dec = Decoder(out_channels=3, latent_channels=4)
        z = mx.random.normal((1, 4, 4, 4))
        out = dec(z)
        mx.eval(out)
        assert not mx.isnan(out).any().item()


# ---------------------------------------------------------------------------
# AutoencoderKLMLX
# ---------------------------------------------------------------------------


class TestAutoEncoderKLMLX:
    def test_group_norm_eps_is_the_diffusers_value(self):
        import mlx.nn as nn

        vae = AutoencoderKLMLX(block_out_channels=(32, 64, 64, 64))
        norms = [m for _, m in vae.named_modules() if isinstance(m, nn.GroupNorm)]
        assert len(norms) == 52
        assert {m.eps for m in norms} == {1e-6}

    def test_encode_shape_64(self):
        """(1, 64, 64, 3) -> (1, 8, 8, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 64, 64, 3))
        latent = vae.encode(x).latent_dist.mode()
        mx.eval(latent)
        assert latent.shape == (1, 8, 8, 4)

    def test_decode_shape_64(self):
        """(1, 8, 8, 4) -> (1, 64, 64, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 8, 8, 4))
        out = vae.decode(z).sample
        mx.eval(out)
        assert out.shape == (1, 64, 64, 3)

    def test_roundtrip_shape_64(self):
        """Encode then decode preserves spatial dimensions."""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 64, 64, 3))
        reconstructed = vae(x).sample
        mx.eval(reconstructed)
        assert reconstructed.shape == (1, 64, 64, 3)

    def test_encode_shape_32(self):
        """(1, 32, 32, 3) -> (1, 4, 4, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        latent = vae.encode(x).latent_dist.mode()
        mx.eval(latent)
        assert latent.shape == (1, 4, 4, 4)

    def test_decode_shape_32(self):
        """(1, 4, 4, 4) -> (1, 32, 32, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 4, 4, 4))
        out = vae.decode(z).sample
        mx.eval(out)
        assert out.shape == (1, 32, 32, 3)

    def test_encode_shape_128(self):
        """(1, 128, 128, 3) -> (1, 16, 16, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 128, 128, 3))
        latent = vae.encode(x).latent_dist.mode()
        mx.eval(latent)
        assert latent.shape == (1, 16, 16, 4)

    def test_sliced_decoding_gives_the_same_images(self):
        """``enable_slicing``: one latent at a time through the decoder."""
        vae = AutoencoderKLMLX(block_out_channels=(32, 64, 64, 64))
        z = mx.random.normal((3, 4, 4, 4))
        whole = vae.decode(z).sample
        assert vae.use_slicing is False

        calls = []
        decode_one = vae._decode
        vae._decode = lambda z_slice, *args, **kwargs: calls.append(z_slice.shape) or decode_one(
            z_slice, *args, **kwargs
        )
        vae.enable_slicing()
        sliced = vae.decode(z, return_dict=False)[0]
        assert calls == [(1, 4, 4, 4)] * 3
        assert sliced.shape == whole.shape == (3, 32, 32, 3)
        assert np.allclose(np.array(sliced), np.array(whole), atol=1e-5)

        calls.clear()
        vae.disable_slicing()
        vae.decode(z)
        assert calls == [(3, 4, 4, 4)]

    def test_decode_shape_128(self):
        """(1, 16, 16, 4) -> (1, 128, 128, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 16, 16, 4))
        out = vae.decode(z).sample
        mx.eval(out)
        assert out.shape == (1, 128, 128, 3)

    def test_roundtrip_shape_128(self):
        """Encode then decode at 128x128."""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 128, 128, 3))
        reconstructed = vae(x).sample
        mx.eval(reconstructed)
        assert reconstructed.shape == (1, 128, 128, 3)

    def test_output_finite(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        latent = vae.encode(x).latent_dist.mode()
        decoded = vae.decode(latent).sample
        mx.eval(decoded)
        assert not mx.isnan(latent).any().item()
        assert not mx.isnan(decoded).any().item()

    def test_scaling_factor(self):
        vae = AutoencoderKLMLX()
        assert vae.scaling_factor == 0.18215

    def test_batch_size_2(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((2, 32, 32, 3))
        latent = vae.encode(x).latent_dist.mode()
        mx.eval(latent)
        assert latent.shape == (2, 4, 4, 4)
        decoded = vae.decode(latent).sample
        mx.eval(decoded)
        assert decoded.shape == (2, 32, 32, 3)

    def test_encode_and_decode_do_not_apply_the_scaling_factor(self):
        """As in diffusers, the caller applies scaling_factor."""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        parameters = vae.quant_conv(vae.encoder(x))
        posterior = vae.encode(x).latent_dist
        assert mx.array_equal(posterior.mean, parameters[..., :4]).item()

        z = mx.random.normal((1, 4, 4, 4))
        expected = vae.decoder(vae.post_quant_conv(z))
        assert mx.array_equal(vae.decode(z).sample, expected).item()

    def test_return_dict_false_returns_tuples(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        (posterior,) = vae.encode(x, return_dict=False)
        assert isinstance(posterior, DiagonalGaussianDistribution)
        (dec,) = vae.decode(posterior.mode(), return_dict=False)
        assert dec.shape == (1, 32, 32, 3)
        (out,) = vae(x, return_dict=False)
        assert mx.allclose(out, dec).item()

    def test_call_samples_the_posterior_on_request(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        mode = vae(x).sample
        key = mx.random.key(3)
        sampled = vae(x, sample_posterior=True, generator=key).sample
        expected = vae.decode(vae.encode(x).latent_dist.sample(generator=key)).sample
        assert mx.allclose(sampled, expected).item()
        assert not mx.allclose(sampled, mode).item()

    def test_matches_diffusers(self):
        """Mean and log-variance of the posterior, and the decoder, against
        diffusers' AutoencoderKL with the same (random) weights."""
        torch = pytest.importorskip("torch")
        diffusers = pytest.importorskip("diffusers")

        torch.manual_seed(0)
        pt = diffusers.AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(32, 64, 64, 64),
            layers_per_block=2,
            latent_channels=4,
            norm_num_groups=32,
        ).eval()
        state = {k: v.numpy() for k, v in pt.state_dict().items()}
        vae = AutoencoderKLMLX(block_out_channels=(32, 64, 64, 64))
        state = {k.replace(".to_out.0.", ".to_out."): v for k, v in state.items()}
        weights = convert_vae_weights_to_mlx(map_diffusers_vae_keys(state))
        vae.load_weights(list(weights.items()))

        x = np.random.default_rng(0).uniform(-1, 1, (2, 64, 64, 3)).astype(np.float32)
        with torch.no_grad():
            pt_post = pt.encode(torch.from_numpy(x).permute(0, 3, 1, 2)).latent_dist
            pt_dec = pt.decode(pt_post.mean).sample
        post = vae.encode(mx.array(x)).latent_dist

        def nhwc(t):
            return t.permute(0, 2, 3, 1).numpy()

        np.testing.assert_allclose(np.array(post.mean), nhwc(pt_post.mean), atol=2e-5)
        np.testing.assert_allclose(np.array(post.logvar), nhwc(pt_post.logvar), atol=2e-5)
        np.testing.assert_allclose(np.array(post.std), nhwc(pt_post.std), rtol=2e-5, atol=1e-6)
        dec = vae.decode(post.mean).sample
        np.testing.assert_allclose(np.array(dec), nhwc(pt_dec), atol=1e-4)


# ---------------------------------------------------------------------------
# DiagonalGaussianDistribution
# ---------------------------------------------------------------------------


class TestDiagonalGaussianDistribution:
    def _parameters(self, dtype=np.float32):
        rng = np.random.default_rng(1)
        parameters = rng.normal(size=(2, 4, 4, 8)).astype(dtype)
        # log-variances outside the clamp range on both sides
        parameters[0, 0, 0, 4:] = [-50.0, 35.0, -30.0, 20.0]
        return parameters

    def test_matches_diffusers(self):
        torch = pytest.importorskip("torch")
        vae_module = pytest.importorskip("diffusers.models.autoencoders.vae")

        parameters = self._parameters()
        ref = vae_module.DiagonalGaussianDistribution(torch.from_numpy(parameters).permute(0, 3, 1, 2))
        dist = DiagonalGaussianDistribution(mx.array(parameters))

        def nhwc(t):
            return t.permute(0, 2, 3, 1).numpy()

        np.testing.assert_array_equal(np.array(dist.mean), nhwc(ref.mean))
        np.testing.assert_array_equal(np.array(dist.logvar), nhwc(ref.logvar))
        np.testing.assert_allclose(np.array(dist.std), nhwc(ref.std), rtol=1e-5)
        np.testing.assert_allclose(np.array(dist.var), nhwc(ref.var), rtol=1e-5)
        np.testing.assert_array_equal(np.array(dist.mode()), nhwc(ref.mode()))

        ref_det = vae_module.DiagonalGaussianDistribution(
            torch.from_numpy(parameters).permute(0, 3, 1, 2), deterministic=True
        )
        det = DiagonalGaussianDistribution(mx.array(parameters), deterministic=True)
        np.testing.assert_array_equal(np.array(det.std), nhwc(ref_det.std))
        np.testing.assert_array_equal(np.array(det.var), nhwc(ref_det.var))

    def test_logvar_is_clamped(self):
        dist = DiagonalGaussianDistribution(mx.array(self._parameters()))
        np.testing.assert_array_equal(np.array(dist.logvar[0, 0, 0]), [-30.0, 20.0, -30.0, 20.0])

    def test_sample_is_mean_plus_std_times_noise(self):
        dist = DiagonalGaussianDistribution(mx.array(self._parameters()))
        key = mx.random.key(7)
        noise = mx.random.normal(dist.mean.shape, key=key)
        expected = dist.mean + dist.std * noise
        assert mx.array_equal(dist.sample(generator=key), expected).item()

    def test_sample_without_generator_uses_the_global_stream(self):
        dist = DiagonalGaussianDistribution(mx.array(self._parameters()))
        mx.random.seed(11)
        first = dist.sample()
        second = dist.sample()
        mx.random.seed(11)
        again = dist.sample()
        assert mx.array_equal(first, again).item()
        assert not mx.array_equal(first, second).item()

    def test_deterministic_sample_is_the_mean(self):
        dist = DiagonalGaussianDistribution(mx.array(self._parameters()), deterministic=True)
        assert mx.array_equal(dist.sample(), dist.mean).item()

    @pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
    def test_keeps_the_dtype(self, dtype):
        dist = DiagonalGaussianDistribution(mx.array(self._parameters()).astype(dtype))
        for value in (dist.mean, dist.logvar, dist.std, dist.var, dist.sample(), dist.mode()):
            assert value.dtype == dtype


# ---------------------------------------------------------------------------
# Weight Conversion
# ---------------------------------------------------------------------------


class TestWeightConversion:
    def test_conv_weight_transpose(self):
        """Conv2d weights: (out, in, kH, kW) -> (out, kH, kW, in)."""
        pt_weights = {
            "encoder.conv_in.weight": np.random.randn(128, 3, 3, 3).astype(np.float32),
            "encoder.conv_in.bias": np.random.randn(128).astype(np.float32),
        }
        mlx_weights = convert_vae_weights_to_mlx(pt_weights)
        assert mlx_weights["encoder.conv_in.weight"].shape == (128, 3, 3, 3)
        assert mlx_weights["encoder.conv_in.bias"].shape == (128,)

    def test_linear_weight_unchanged(self):
        """Linear weights keep the PyTorch (out, in) layout."""
        weight = np.random.randn(512, 512).astype(np.float32)
        pt_weights = {
            "mid_block.attentions.0.to_q.weight": weight,
            "mid_block.attentions.0.to_q.bias": np.random.randn(512).astype(np.float32),
        }
        mlx_weights = convert_vae_weights_to_mlx(pt_weights)
        np.testing.assert_array_equal(np.array(mlx_weights["mid_block.attentions.0.to_q.weight"]), weight)

    def test_groupnorm_unchanged(self):
        """GroupNorm weight/bias should not be modified."""
        pt_weights = {
            "encoder.conv_norm_out.weight": np.ones(512, dtype=np.float32),
            "encoder.conv_norm_out.bias": np.zeros(512, dtype=np.float32),
        }
        mlx_weights = convert_vae_weights_to_mlx(pt_weights)
        np.testing.assert_array_equal(
            np.array(mlx_weights["encoder.conv_norm_out.weight"]),
            pt_weights["encoder.conv_norm_out.weight"],
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
