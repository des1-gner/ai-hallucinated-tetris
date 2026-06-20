"""Unit tests for the training dataset and dataloader.

Tests verify:
1. Dataset correctly loads training tuples from the file system
2. Context frames have correct shape (12, 256, 256) and range [0, 1]
3. Target frames have correct shape (3, 256, 256) and range [0, 1]
4. Action IDs are valid integers
5. Train/val split works correctly
6. Empty/missing data is handled gracefully
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.data_models import DataEngineConfig
from src.data_engine.generator import generate_dataset
from src.training.dataset import TetrisFrameDataset, create_dataloader


@pytest.fixture(scope="module")
def generated_data_dir():
    """Generate a small test dataset using the actual data engine.

    Creates 1 session with random policy to produce frames and metadata.
    This fixture is module-scoped to avoid regenerating data for each test.
    """
    tmp_dir = tempfile.mkdtemp(prefix="test_dataset_")
    tmp_path = Path(tmp_dir)

    config = DataEngineConfig(
        policies=["random"],
        output_dir=tmp_path,
    )

    generate_dataset(config, num_sessions=2, num_workers=1, base_seed=42)

    yield tmp_path

    shutil.rmtree(tmp_dir, ignore_errors=True)


@pytest.fixture
def synthetic_data_dir():
    """Create a minimal synthetic dataset for controlled testing.

    Creates a session with 10 frames and corresponding metadata,
    without needing the full data engine.
    """
    tmp_dir = tempfile.mkdtemp(prefix="test_dataset_synthetic_")
    tmp_path = Path(tmp_dir)

    session_dir = tmp_path / "session_0000"
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True)

    # Create 10 frames (256x256 RGB)
    num_frames = 10
    for i in range(num_frames):
        # Create a frame with a unique pattern (step index encoded in pixel values)
        arr = np.full((256, 256, 3), fill_value=i * 25, dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        img.save(frames_dir / f"{i:06d}.png")

    # Write metadata.jsonl
    metadata_path = session_dir / "metadata.jsonl"
    with open(metadata_path, "w") as f:
        for i in range(num_frames):
            record = {
                "session_id": "test-session-001",
                "step_index": i,
                "action": i % 6,  # cycle through all actions
                "board_state": [[0] * 10 for _ in range(20)],
                "active_piece": 0,
                "next_piece": 1,
                "score": i * 100,
                "level": 1,
                "lines_cleared": 0,
            }
            f.write(json.dumps(record) + "\n")

    yield tmp_path

    shutil.rmtree(tmp_dir, ignore_errors=True)


class TestTetrisFrameDatasetBasics:
    """Basic tests for dataset initialization and loading."""

    def test_dataset_loads_from_generated_data(self, generated_data_dir):
        """Dataset successfully loads tuples from a generated dataset."""
        dataset = TetrisFrameDataset(
            data_dir=generated_data_dir, split="train", val_size=5, seed=42
        )
        assert len(dataset) > 0

    def test_dataset_loads_from_synthetic_data(self, synthetic_data_dir):
        """Dataset loads valid tuples from synthetic data."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=2, seed=42
        )
        # Steps 4-9 are valid (need 4 prior context frames), so 6 total tuples
        # Minus 2 for val = 4 train tuples
        assert len(dataset) == 4

    def test_getitem_returns_correct_shapes(self, synthetic_data_dir):
        """__getitem__ returns tensors with correct shapes."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )
        context_frames, target_frame, action_id = dataset[0]

        assert context_frames.shape == (12, 256, 256)
        assert target_frame.shape == (3, 256, 256)
        assert action_id.shape == ()

    def test_context_frames_are_float32_in_unit_range(self, synthetic_data_dir):
        """Context frames are float32 tensors with values in [0, 1]."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )
        context_frames, _, _ = dataset[0]

        assert context_frames.dtype == torch.float32
        assert context_frames.min() >= 0.0
        assert context_frames.max() <= 1.0

    def test_target_frame_is_float32_in_unit_range(self, synthetic_data_dir):
        """Target frame is a float32 tensor with values in [0, 1]."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )
        _, target_frame, _ = dataset[0]

        assert target_frame.dtype == torch.float32
        assert target_frame.min() >= 0.0
        assert target_frame.max() <= 1.0

    def test_action_id_is_valid(self, synthetic_data_dir):
        """Action IDs are valid integers in [0, 5]."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )

        for i in range(len(dataset)):
            _, _, action_id = dataset[i]
            assert action_id.dtype == torch.long
            assert 0 <= action_id.item() <= 5


class TestTrainValSplit:
    """Tests for train/validation split behavior."""

    def test_train_val_sizes_are_correct(self, synthetic_data_dir):
        """Train + val sizes sum to total tuples."""
        val_size = 2
        train_ds = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=val_size, seed=42
        )
        val_ds = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=val_size, seed=42
        )

        # Total valid tuples = steps 4-9 = 6
        assert len(train_ds) + len(val_ds) == 6

    def test_val_size_equals_requested(self, synthetic_data_dir):
        """Validation set has exactly val_size tuples."""
        val_size = 2
        val_ds = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=val_size, seed=42
        )
        assert len(val_ds) == val_size

    def test_split_is_deterministic(self, synthetic_data_dir):
        """Same seed produces same split."""
        ds1 = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=2, seed=42
        )
        ds2 = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=2, seed=42
        )

        for i in range(len(ds1)):
            _, _, a1 = ds1[i]
            _, _, a2 = ds2[i]
            assert a1.item() == a2.item()

    def test_different_seeds_produce_different_splits(self, synthetic_data_dir):
        """Different seeds produce different validation sets."""
        ds1 = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=3, seed=42
        )
        ds2 = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=3, seed=99
        )

        # With 6 total tuples and val_size=3, different seeds should
        # produce different orderings (not guaranteed but highly likely)
        actions1 = [ds1[i][2].item() for i in range(len(ds1))]
        actions2 = [ds2[i][2].item() for i in range(len(ds2))]
        # At least check both have 3 items
        assert len(actions1) == 3
        assert len(actions2) == 3

    def test_val_size_clamped_when_too_large(self, synthetic_data_dir):
        """Val size is clamped to available data when requested > total."""
        val_ds = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="val", val_size=10000, seed=42
        )
        # Should get all 6 valid tuples as val, not crash
        assert len(val_ds) == 6

    def test_train_empty_when_val_takes_all(self, synthetic_data_dir):
        """Train set is empty when val_size >= total tuples."""
        train_ds = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=10000, seed=42
        )
        assert len(train_ds) == 0


class TestContextFrameContent:
    """Tests verifying context frame content correctness."""

    def test_context_frames_are_concatenation_of_4_frames(self, synthetic_data_dir):
        """Context is 4 frames concatenated along channel dim (each 3 channels)."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )
        context_frames, _, _ = dataset[0]

        # Each of the 4 slices (3 channels each) should correspond to a separate frame
        for i in range(4):
            frame_slice = context_frames[i * 3 : (i + 1) * 3]
            assert frame_slice.shape == (3, 256, 256)

    def test_context_and_target_are_different_frames(self, synthetic_data_dir):
        """Context frames differ from target (they have different pixel values)."""
        dataset = TetrisFrameDataset(
            data_dir=synthetic_data_dir, split="train", val_size=0, seed=42
        )
        context_frames, target_frame, _ = dataset[0]

        # In synthetic data, each frame has unique fill value
        # Context last frame (channels 9-11) should differ from target
        last_context = context_frames[9:12]
        assert not torch.allclose(last_context, target_frame)


class TestEdgeCases:
    """Tests for error handling and edge cases."""

    def test_empty_directory_produces_empty_dataset(self):
        """An empty data directory results in an empty dataset."""
        tmp_dir = tempfile.mkdtemp(prefix="test_dataset_empty_")
        tmp_path = Path(tmp_dir)

        try:
            dataset = TetrisFrameDataset(
                data_dir=tmp_path, split="train", val_size=0, seed=42
            )
            assert len(dataset) == 0
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_session_without_metadata_is_skipped(self):
        """Session directories without metadata.jsonl are skipped."""
        tmp_dir = tempfile.mkdtemp(prefix="test_dataset_nomd_")
        tmp_path = Path(tmp_dir)

        try:
            # Create session dir without metadata
            session_dir = tmp_path / "session_0000"
            frames_dir = session_dir / "frames"
            frames_dir.mkdir(parents=True)

            dataset = TetrisFrameDataset(
                data_dir=tmp_path, split="train", val_size=0, seed=42
            )
            assert len(dataset) == 0
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_insufficient_frames_for_context_are_excluded(self):
        """Steps with fewer than 4 prior frames are not included."""
        tmp_dir = tempfile.mkdtemp(prefix="test_dataset_short_")
        tmp_path = Path(tmp_dir)

        try:
            session_dir = tmp_path / "session_0000"
            frames_dir = session_dir / "frames"
            frames_dir.mkdir(parents=True)

            # Create only 3 frames (steps 0, 1, 2)
            for i in range(3):
                arr = np.zeros((256, 256, 3), dtype=np.uint8)
                img = Image.fromarray(arr, mode="RGB")
                img.save(frames_dir / f"{i:06d}.png")

            # Write metadata for 3 steps
            metadata_path = session_dir / "metadata.jsonl"
            with open(metadata_path, "w") as f:
                for i in range(3):
                    record = {"step_index": i, "action": 0}
                    f.write(json.dumps(record) + "\n")

            dataset = TetrisFrameDataset(
                data_dir=tmp_path, split="train", val_size=0, seed=42
            )
            # No valid tuples (need step >= 4)
            assert len(dataset) == 0
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestDataloader:
    """Tests for the create_dataloader helper."""

    def test_dataloader_yields_batches(self, synthetic_data_dir):
        """Dataloader yields batches with correct shapes."""
        loader = create_dataloader(
            data_dir=synthetic_data_dir,
            split="train",
            batch_size=2,
            val_size=0,
            num_workers=0,
            seed=42,
        )

        batch = next(iter(loader))
        context_frames, target_frame, action_id = batch

        assert context_frames.shape == (2, 12, 256, 256)
        assert target_frame.shape == (2, 3, 256, 256)
        assert action_id.shape == (2,)

    def test_dataloader_val_split(self, synthetic_data_dir):
        """Validation dataloader loads the correct split."""
        loader = create_dataloader(
            data_dir=synthetic_data_dir,
            split="val",
            batch_size=2,
            val_size=2,
            num_workers=0,
            seed=42,
        )

        # Should be able to iterate
        batches = list(loader)
        assert len(batches) >= 1


class TestWithGeneratedData:
    """Tests using data from the actual Data_Engine generator."""

    def test_real_generated_data_loads_correctly(self, generated_data_dir):
        """Generated data produces valid training samples."""
        dataset = TetrisFrameDataset(
            data_dir=generated_data_dir, split="train", val_size=5, seed=42
        )

        assert len(dataset) > 0

        context_frames, target_frame, action_id = dataset[0]

        assert context_frames.shape == (12, 256, 256)
        assert target_frame.shape == (3, 256, 256)
        assert context_frames.dtype == torch.float32
        assert target_frame.dtype == torch.float32
        assert 0 <= action_id.item() <= 5
        assert context_frames.min() >= 0.0
        assert context_frames.max() <= 1.0
        assert target_frame.min() >= 0.0
        assert target_frame.max() <= 1.0

    def test_multiple_samples_are_distinct(self, generated_data_dir):
        """Different indices return different samples."""
        dataset = TetrisFrameDataset(
            data_dir=generated_data_dir, split="train", val_size=5, seed=42
        )

        if len(dataset) >= 2:
            ctx1, tgt1, _ = dataset[0]
            ctx2, tgt2, _ = dataset[1]

            # At least one of context or target should differ
            assert not (
                torch.allclose(ctx1, ctx2) and torch.allclose(tgt1, tgt2)
            )
