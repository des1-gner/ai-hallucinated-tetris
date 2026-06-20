"""Unit tests for TrainingPipeline: train_step, gradient accumulation, mixed precision."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data_models import ModelConfig, TrainingConfig
from src.training.pipeline import TrainingPipeline


@pytest.fixture
def small_model_config() -> ModelConfig:
    """Small model config for fast testing."""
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
def training_config(small_model_config: ModelConfig) -> TrainingConfig:
    """Training config with small model and short accumulation."""
    return TrainingConfig(
        model=small_model_config,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-3,
        lr_warmup_steps=10,
        max_train_steps=100,
        mixed_precision=False,
    )


@pytest.fixture
def pipeline(training_config: TrainingConfig) -> TrainingPipeline:
    """Create a training pipeline with small config."""
    return TrainingPipeline(training_config)


@pytest.fixture
def dummy_batch(small_model_config: ModelConfig) -> tuple:
    """Create a dummy training batch."""
    batch_size = 2
    h = w = small_model_config.image_size
    context_frames = torch.randn(batch_size, 12, h, w)
    target_frame = torch.randn(batch_size, 3, h, w)
    action_id = torch.randint(0, 6, (batch_size,))
    return context_frames, target_frame, action_id


class TestTrainStep:
    """Test that train_step() returns a valid loss."""

    def test_train_step_returns_float(self, pipeline: TrainingPipeline, dummy_batch: tuple) -> None:
        """train_step() should return a float loss value."""
        loss = pipeline.train_step(dummy_batch)
        assert isinstance(loss, float)
        assert loss > 0.0  # MSE loss on random data should be positive

    def test_train_step_loss_is_finite(self, pipeline: TrainingPipeline, dummy_batch: tuple) -> None:
        """train_step() loss should be finite (not NaN or inf)."""
        loss = pipeline.train_step(dummy_batch)
        assert not torch.isnan(torch.tensor(loss))
        assert not torch.isinf(torch.tensor(loss))


class TestGradientAccumulation:
    """Test that gradient accumulation delays optimizer step correctly."""

    def test_params_unchanged_before_accumulation_threshold(
        self, pipeline: TrainingPipeline, dummy_batch: tuple
    ) -> None:
        """Parameters should not update until gradient_accumulation_steps micro-batches."""
        # Store initial parameters
        initial_params = {
            name: p.clone() for name, p in pipeline.frame_generator.named_parameters()
        }

        # Run fewer steps than accumulation threshold
        # With gradient_accumulation_steps=4, 3 steps should NOT trigger optimizer
        for _ in range(pipeline.config.gradient_accumulation_steps - 1):
            pipeline.train_step(dummy_batch)

        # Verify global_step hasn't incremented
        assert pipeline.global_step == 0

        # Parameters should not have been updated by optimizer
        # (gradients accumulate but optimizer.step() hasn't been called)
        for name, p in pipeline.frame_generator.named_parameters():
            assert torch.equal(initial_params[name], p), (
                f"Parameter {name} changed before accumulation threshold"
            )

    def test_params_update_at_accumulation_threshold(
        self, pipeline: TrainingPipeline, dummy_batch: tuple
    ) -> None:
        """Parameters should update after gradient_accumulation_steps micro-batches."""
        accum = pipeline.config.gradient_accumulation_steps

        # First accumulation cycle triggers optimizer step but LR=0 at step 0 (warmup).
        # Do a full first cycle to advance scheduler past lr=0.
        for _ in range(accum):
            pipeline.train_step(dummy_batch)

        assert pipeline.global_step == 1

        # Now store parameters AFTER the first (zero-lr) step
        initial_params = {
            name: p.clone() for name, p in pipeline.frame_generator.named_parameters()
        }

        # Second cycle: LR is now nonzero (1/warmup_steps), so parameters should change
        for _ in range(accum):
            pipeline.train_step(dummy_batch)

        assert pipeline.global_step == 2

        # At least some parameters should have changed
        any_changed = False
        for name, p in pipeline.frame_generator.named_parameters():
            if not torch.equal(initial_params[name], p):
                any_changed = True
                break

        assert any_changed, "No parameters changed after accumulation threshold with nonzero LR"


class TestMixedPrecision:
    """Test mixed precision path doesn't crash."""

    def test_fp32_path_works(self, pipeline: TrainingPipeline, dummy_batch: tuple) -> None:
        """FP32 training path (no scaler) should work without errors."""
        # pipeline fixture has mixed_precision=False
        assert pipeline.scaler is None
        loss = pipeline.train_step(dummy_batch)
        assert isinstance(loss, float)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_fp16_path_works(self, small_model_config: ModelConfig) -> None:
        """FP16 training path (with scaler) should work on GPU."""
        config = TrainingConfig(
            model=small_model_config,
            batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            lr_warmup_steps=10,
            max_train_steps=10,
            mixed_precision=True,
        )
        pipe = TrainingPipeline(config)
        assert pipe.scaler is not None

        h = w = small_model_config.image_size
        batch = (
            torch.randn(2, 12, h, w),
            torch.randn(2, 3, h, w),
            torch.randint(0, 6, (2,)),
        )
        loss = pipe.train_step(batch)
        assert isinstance(loss, float)


class TestLRWarmup:
    """Test that learning rate warmup is applied correctly."""

    def test_lr_starts_at_zero(self, pipeline: TrainingPipeline) -> None:
        """At step 0, LR should be 0 (warmup starts from zero)."""
        # LambdaLR at step 0: lr_lambda(0) = 0/warmup_steps = 0
        lr = pipeline.scheduler.get_last_lr()[0]
        assert lr == 0.0

    def test_lr_increases_during_warmup(
        self, pipeline: TrainingPipeline, dummy_batch: tuple
    ) -> None:
        """LR should increase after optimizer steps during warmup period."""
        # Do enough micro-batches to trigger two optimizer steps
        accum = pipeline.config.gradient_accumulation_steps
        for _ in range(accum):
            pipeline.train_step(dummy_batch)

        lr_after_one_step = pipeline.scheduler.get_last_lr()[0]

        for _ in range(accum):
            pipeline.train_step(dummy_batch)

        lr_after_two_steps = pipeline.scheduler.get_last_lr()[0]

        # LR should increase during warmup
        assert lr_after_two_steps > lr_after_one_step


class TestTrainLoop:
    """Test the full train() method with a small dataloader."""

    def test_train_runs_to_completion(self, small_model_config: ModelConfig) -> None:
        """train() should run until max_train_steps is reached."""
        config = TrainingConfig(
            model=small_model_config,
            batch_size=2,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            lr_warmup_steps=5,
            max_train_steps=3,
            mixed_precision=False,
        )
        pipe = TrainingPipeline(config)

        h = w = small_model_config.image_size
        # Create a small dataset
        dataset = TensorDataset(
            torch.randn(8, 12, h, w),
            torch.randn(8, 3, h, w),
            torch.randint(0, 6, (8,)),
        )
        dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

        pipe.train(dataloader)

        assert pipe.global_step >= config.max_train_steps
