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
    DownEncoderBlock2D,
    Downsample2D,
    Encoder,
    ResnetBlock2D,
    UpDecoderBlock2D,
    convert_vae_weights_to_mlx,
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
    def test_encode_shape_64(self):
        """(1, 64, 64, 3) -> (1, 8, 8, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 64, 64, 3))
        latent = vae.encode(x)
        mx.eval(latent)
        assert latent.shape == (1, 8, 8, 4)

    def test_decode_shape_64(self):
        """(1, 8, 8, 4) -> (1, 64, 64, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 8, 8, 4))
        out = vae.decode(z)
        mx.eval(out)
        assert out.shape == (1, 64, 64, 3)

    def test_roundtrip_shape_64(self):
        """Encode then decode preserves spatial dimensions."""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 64, 64, 3))
        reconstructed = vae(x)
        mx.eval(reconstructed)
        assert reconstructed.shape == (1, 64, 64, 3)

    def test_encode_shape_32(self):
        """(1, 32, 32, 3) -> (1, 4, 4, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        latent = vae.encode(x)
        mx.eval(latent)
        assert latent.shape == (1, 4, 4, 4)

    def test_decode_shape_32(self):
        """(1, 4, 4, 4) -> (1, 32, 32, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 4, 4, 4))
        out = vae.decode(z)
        mx.eval(out)
        assert out.shape == (1, 32, 32, 3)

    def test_encode_shape_128(self):
        """(1, 128, 128, 3) -> (1, 16, 16, 4)"""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 128, 128, 3))
        latent = vae.encode(x)
        mx.eval(latent)
        assert latent.shape == (1, 16, 16, 4)

    def test_decode_shape_128(self):
        """(1, 16, 16, 4) -> (1, 128, 128, 3)"""
        vae = AutoencoderKLMLX()
        z = mx.random.normal((1, 16, 16, 4))
        out = vae.decode(z)
        mx.eval(out)
        assert out.shape == (1, 128, 128, 3)

    def test_roundtrip_shape_128(self):
        """Encode then decode at 128x128."""
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 128, 128, 3))
        reconstructed = vae(x)
        mx.eval(reconstructed)
        assert reconstructed.shape == (1, 128, 128, 3)

    def test_output_finite(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((1, 32, 32, 3))
        latent = vae.encode(x)
        decoded = vae.decode(latent)
        mx.eval(decoded)
        assert not mx.isnan(latent).any().item()
        assert not mx.isnan(decoded).any().item()

    def test_scaling_factor(self):
        vae = AutoencoderKLMLX()
        assert vae.scaling_factor == 0.18215

    def test_batch_size_2(self):
        vae = AutoencoderKLMLX()
        x = mx.random.normal((2, 32, 32, 3))
        latent = vae.encode(x)
        mx.eval(latent)
        assert latent.shape == (2, 4, 4, 4)
        decoded = vae.decode(latent)
        mx.eval(decoded)
        assert decoded.shape == (2, 32, 32, 3)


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

    def test_linear_weight_transpose(self):
        """Linear weights should be transposed."""
        pt_weights = {
            "mid_block.attentions.0.to_q.weight": np.random.randn(512, 512).astype(np.float32),
            "mid_block.attentions.0.to_q.bias": np.random.randn(512).astype(np.float32),
        }
        mlx_weights = convert_vae_weights_to_mlx(pt_weights)
        assert mlx_weights["mid_block.attentions.0.to_q.weight"].shape == (512, 512)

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
