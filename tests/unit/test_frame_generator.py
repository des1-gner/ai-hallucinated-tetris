"""Unit tests for FrameGenerator: forward pass, DDIM generation, and input validation."""

import pytest
import torch

from src.data_models import ModelConfig
from src.model.frame_generator import FrameGenerator, InvalidInputError


# Use a small config for test speed
@pytest.fixture
def small_config() -> ModelConfig:
    return ModelConfig(
        image_size=64,
        in_channels=3,
        context_channels=12,
        model_channels=32,
        channel_mult=(1, 2, 4),
        num_res_blocks=1,
        attention_resolutions=(16, 8),
        action_embed_dim=32,
        num_actions=6,
        dropout=0.0,
        use_fp16=False,
    )


@pytest.fixture
def frame_generator(small_config: ModelConfig) -> FrameGenerator:
    model = FrameGenerator(small_config)
    model.eval()
    return model


class TestFrameGeneratorForward:
    """Test forward() produces correct output shape."""

    def test_forward_output_shape(self, frame_generator: FrameGenerator, small_config: ModelConfig) -> None:
        """forward() should produce (B, 3, H, W) noise prediction."""
        batch_size = 2
        h = w = small_config.image_size

        noisy_frame = torch.randn(batch_size, 3, h, w)
        timestep = torch.randint(0, 1000, (batch_size,))
        context_frames = torch.randn(batch_size, 12, h, w)
        action_embedding = torch.randn(batch_size, small_config.action_embed_dim)

        output = frame_generator(noisy_frame, timestep, context_frames, action_embedding)

        assert output.shape == (batch_size, 3, h, w)

    def test_forward_batch_size_one(self, frame_generator: FrameGenerator, small_config: ModelConfig) -> None:
        """forward() works with batch size 1."""
        h = w = small_config.image_size

        noisy_frame = torch.randn(1, 3, h, w)
        timestep = torch.randint(0, 1000, (1,))
        context_frames = torch.randn(1, 12, h, w)
        action_embedding = torch.randn(1, small_config.action_embed_dim)

        output = frame_generator(noisy_frame, timestep, context_frames, action_embedding)

        assert output.shape == (1, 3, h, w)


class TestFrameGeneratorGenerate:
    """Test generate() method: DDIM sampling output shape and value range."""

    def test_generate_output_shape(self, frame_generator: FrameGenerator, small_config: ModelConfig) -> None:
        """generate() should produce (B, 3, H, W) output."""
        batch_size = 2
        h = w = small_config.image_size

        context_frames = torch.randn(batch_size, 12, h, w)
        action_embedding = torch.randn(batch_size, small_config.action_embed_dim)

        output = frame_generator.generate(
            context_frames, action_embedding, num_steps=3, guidance_scale=3.0
        )

        assert output.shape == (batch_size, 3, h, w)

    def test_generate_output_range(self, frame_generator: FrameGenerator, small_config: ModelConfig) -> None:
        """generate() output values should be clamped to [0, 1]."""
        h = w = small_config.image_size

        context_frames = torch.randn(1, 12, h, w)
        action_embedding = torch.randn(1, small_config.action_embed_dim)

        output = frame_generator.generate(
            context_frames, action_embedding, num_steps=3, guidance_scale=3.0
        )

        assert output.min() >= 0.0
        assert output.max() <= 1.0

    def test_generate_reproducible_with_generator(
        self, frame_generator: FrameGenerator, small_config: ModelConfig
    ) -> None:
        """generate() should be reproducible when using same torch.Generator seed."""
        h = w = small_config.image_size

        context_frames = torch.randn(1, 12, h, w)
        action_embedding = torch.randn(1, small_config.action_embed_dim)

        gen1 = torch.Generator().manual_seed(42)
        output1 = frame_generator.generate(
            context_frames, action_embedding, num_steps=3, guidance_scale=3.0, generator=gen1
        )

        gen2 = torch.Generator().manual_seed(42)
        output2 = frame_generator.generate(
            context_frames, action_embedding, num_steps=3, guidance_scale=3.0, generator=gen2
        )

        assert torch.allclose(output1, output2)


class TestFrameGeneratorInputValidation:
    """Test that invalid inputs raise InvalidInputError."""

    def test_context_frames_too_few_channels(
        self, frame_generator: FrameGenerator, small_config: ModelConfig
    ) -> None:
        """Context with fewer than 12 channels should raise InvalidInputError."""
        h = w = small_config.image_size

        # Only 9 channels (3 frames instead of 4)
        context_frames = torch.randn(1, 9, h, w)
        action_embedding = torch.randn(1, small_config.action_embed_dim)

        with pytest.raises(InvalidInputError, match="at least 12 channels"):
            frame_generator.generate(context_frames, action_embedding)

    def test_context_frames_three_channels(
        self, frame_generator: FrameGenerator, small_config: ModelConfig
    ) -> None:
        """Context with only 3 channels (1 frame) should raise InvalidInputError."""
        h = w = small_config.image_size

        context_frames = torch.randn(1, 3, h, w)
        action_embedding = torch.randn(1, small_config.action_embed_dim)

        with pytest.raises(InvalidInputError, match="at least 12 channels"):
            frame_generator.generate(context_frames, action_embedding)

    def test_invalid_action_embedding_dim(
        self, frame_generator: FrameGenerator, small_config: ModelConfig
    ) -> None:
        """Action embedding with wrong dimensions should raise InvalidInputError."""
        h = w = small_config.image_size

        context_frames = torch.randn(1, 12, h, w)
        # Wrong embed dim (128 instead of 32)
        action_embedding = torch.randn(1, 128)

        with pytest.raises(InvalidInputError, match="action_embedding"):
            frame_generator.generate(context_frames, action_embedding)

    def test_1d_action_embedding_raises(
        self, frame_generator: FrameGenerator, small_config: ModelConfig
    ) -> None:
        """1D action embedding tensor should raise InvalidInputError."""
        h = w = small_config.image_size

        context_frames = torch.randn(1, 12, h, w)
        action_embedding = torch.randn(small_config.action_embed_dim)  # Missing batch dim

        with pytest.raises(InvalidInputError):
            frame_generator.generate(context_frames, action_embedding)
