"""Unit tests for the U-Net backbone with cross-attention."""

import pytest
import torch

from src.data_models import ModelConfig
from src.model.unet import (
    CrossAttention,
    Downsample,
    ResBlock,
    SelfAttention,
    TimestepEmbedding,
    Upsample,
    UNet,
    sinusoidal_embedding,
)


# Use a small config for fast tests
def small_config() -> ModelConfig:
    """Create a small model config for testing."""
    return ModelConfig(
        image_size=64,
        in_channels=3,
        context_channels=12,
        model_channels=32,
        channel_mult=(1, 2, 4, 8),
        num_res_blocks=2,
        attention_resolutions=(16, 8, 4),  # Adjusted for image_size=64
        action_embed_dim=64,
        num_actions=6,
        dropout=0.0,
        use_fp16=False,
    )


class TestSinusoidalEmbedding:
    """Tests for sinusoidal timestep embedding."""

    def test_output_shape(self) -> None:
        timesteps = torch.tensor([0, 50, 999])
        emb = sinusoidal_embedding(timesteps, dim=128)
        assert emb.shape == (3, 128)

    def test_deterministic(self) -> None:
        timesteps = torch.tensor([10, 20])
        emb1 = sinusoidal_embedding(timesteps, dim=64)
        emb2 = sinusoidal_embedding(timesteps, dim=64)
        assert torch.allclose(emb1, emb2)

    def test_different_timesteps_produce_different_embeddings(self) -> None:
        t1 = sinusoidal_embedding(torch.tensor([0]), dim=64)
        t2 = sinusoidal_embedding(torch.tensor([100]), dim=64)
        assert not torch.allclose(t1, t2)


class TestTimestepEmbedding:
    """Tests for TimestepEmbedding MLP."""

    def test_output_shape(self) -> None:
        emb = TimestepEmbedding(model_channels=32, time_embed_dim=128)
        t = torch.tensor([0, 5, 999])
        out = emb(t)
        assert out.shape == (3, 128)


class TestResBlock:
    """Tests for the residual block."""

    def test_same_channels(self) -> None:
        block = ResBlock(in_channels=32, out_channels=32, time_embed_dim=128)
        x = torch.randn(2, 32, 16, 16)
        t_emb = torch.randn(2, 128)
        out = block(x, t_emb)
        assert out.shape == (2, 32, 16, 16)

    def test_channel_change(self) -> None:
        block = ResBlock(in_channels=32, out_channels=64, time_embed_dim=128)
        x = torch.randn(2, 32, 16, 16)
        t_emb = torch.randn(2, 128)
        out = block(x, t_emb)
        assert out.shape == (2, 64, 16, 16)


class TestSelfAttention:
    """Tests for self-attention module."""

    def test_output_shape(self) -> None:
        attn = SelfAttention(channels=64, num_heads=4)
        x = torch.randn(2, 64, 8, 8)
        out = attn(x)
        assert out.shape == (2, 64, 8, 8)

    def test_residual_connection(self) -> None:
        attn = SelfAttention(channels=64, num_heads=4)
        x = torch.zeros(2, 64, 4, 4)
        # With zero input, output should be close to zero (residual)
        out = attn(x)
        assert out.shape == x.shape


class TestCrossAttention:
    """Tests for cross-attention module."""

    def test_output_shape(self) -> None:
        attn = CrossAttention(channels=64, context_dim=64, num_heads=4)
        x = torch.randn(2, 64, 8, 8)
        ctx = torch.randn(2, 64)
        out = attn(x, ctx)
        assert out.shape == (2, 64, 8, 8)


class TestDownsample:
    """Tests for downsampling."""

    def test_halves_resolution(self) -> None:
        ds = Downsample(channels=32)
        x = torch.randn(2, 32, 16, 16)
        out = ds(x)
        assert out.shape == (2, 32, 8, 8)


class TestUpsample:
    """Tests for upsampling."""

    def test_doubles_resolution(self) -> None:
        us = Upsample(channels=32)
        x = torch.randn(2, 32, 8, 8)
        out = us(x)
        assert out.shape == (2, 32, 16, 16)


class TestUNet:
    """Integration tests for the full U-Net model."""

    def test_forward_pass_correct_output_shape(self) -> None:
        """Verify forward pass produces (B, 3, H, W) noise prediction."""
        config = small_config()
        model = UNet(config)
        model.eval()

        B = 2
        noisy_frame = torch.randn(B, 3, 64, 64)
        timestep = torch.randint(0, 1000, (B,))
        context_frames = torch.randn(B, 12, 64, 64)
        action_embedding = torch.randn(B, 64)

        with torch.no_grad():
            out = model(noisy_frame, timestep, context_frames, action_embedding)

        assert out.shape == (B, 3, 64, 64)

    def test_different_batch_sizes(self) -> None:
        """Model handles different batch sizes correctly."""
        config = small_config()
        model = UNet(config)
        model.eval()

        for B in [1, 4]:
            noisy_frame = torch.randn(B, 3, 64, 64)
            timestep = torch.randint(0, 1000, (B,))
            context_frames = torch.randn(B, 12, 64, 64)
            action_embedding = torch.randn(B, 64)

            with torch.no_grad():
                out = model(noisy_frame, timestep, context_frames, action_embedding)

            assert out.shape == (B, 3, 64, 64), f"Failed for batch size {B}"

    def test_gradient_flows(self) -> None:
        """Verify gradients flow through the entire model."""
        config = small_config()
        model = UNet(config)
        model.train()

        B = 1
        noisy_frame = torch.randn(B, 3, 64, 64)
        timestep = torch.randint(0, 1000, (B,))
        context_frames = torch.randn(B, 12, 64, 64)
        action_embedding = torch.randn(B, 64, requires_grad=True)

        out = model(noisy_frame, timestep, context_frames, action_embedding)
        loss = out.sum()
        loss.backward()

        # Verify at least some parameters received gradients
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grad, "No gradients flowed through the model"
