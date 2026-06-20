"""Unit tests for the CheckpointManager."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from src.training.checkpoint import CheckpointError, CheckpointManager


class SmallModel(nn.Module):
    """A tiny model for testing checkpointing."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def _make_training_components():
    """Create a small model, optimizer, and scheduler for testing."""
    model = SmallModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    return model, optimizer, scheduler


class TestCheckpointSave:
    """Tests for save_checkpoint."""

    def test_save_creates_expected_files(self, tmp_path: Path) -> None:
        """save_checkpoint creates model.pt, optimizer.pt, scheduler.pt, meta.json."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        checkpoint_dir = manager.save_checkpoint(
            step=1000, model=model, optimizer=optimizer, scheduler=scheduler
        )

        assert (checkpoint_dir / "model.pt").exists()
        assert (checkpoint_dir / "optimizer.pt").exists()
        assert (checkpoint_dir / "scheduler.pt").exists()
        assert (checkpoint_dir / "meta.json").exists()

    def test_save_creates_correct_directory_name(self, tmp_path: Path) -> None:
        """save_checkpoint creates directory with zero-padded step number."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        checkpoint_dir = manager.save_checkpoint(
            step=42, model=model, optimizer=optimizer, scheduler=scheduler
        )

        assert checkpoint_dir.name == "step_000042"

    def test_save_meta_json_contains_step(self, tmp_path: Path) -> None:
        """meta.json contains the correct step count."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        checkpoint_dir = manager.save_checkpoint(
            step=5000, model=model, optimizer=optimizer, scheduler=scheduler
        )

        with open(checkpoint_dir / "meta.json") as f:
            meta = json.load(f)
        assert meta["step"] == 5000

    def test_save_meta_json_contains_config(self, tmp_path: Path) -> None:
        """meta.json stores the provided config."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)
        config = {"learning_rate": 1e-4, "batch_size": 8}

        checkpoint_dir = manager.save_checkpoint(
            step=100, model=model, optimizer=optimizer, scheduler=scheduler, config=config
        )

        with open(checkpoint_dir / "meta.json") as f:
            meta = json.load(f)
        assert meta["config"] == config

    def test_save_retries_on_failure_then_raises(self, tmp_path: Path) -> None:
        """save_checkpoint retries once on write failure, raises CheckpointError."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        with patch("torch.save", side_effect=OSError("disk full")):
            with pytest.raises(CheckpointError, match="Failed to save checkpoint"):
                manager.save_checkpoint(
                    step=100, model=model, optimizer=optimizer, scheduler=scheduler
                )


class TestCheckpointLoad:
    """Tests for load_checkpoint."""

    def test_load_restores_step_count(self, tmp_path: Path) -> None:
        """load_checkpoint returns the correct step count."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        checkpoint_dir = manager.save_checkpoint(
            step=7500, model=model, optimizer=optimizer, scheduler=scheduler
        )

        model2, optimizer2, scheduler2 = _make_training_components()
        step = manager.load_checkpoint(checkpoint_dir, model2, optimizer2, scheduler2)
        assert step == 7500

    def test_load_round_trip_optimizer_state(self, tmp_path: Path) -> None:
        """save then load produces identical optimizer state."""
        model, optimizer, scheduler = _make_training_components()

        # Do a training step to give optimizer non-trivial state
        x = torch.randn(2, 4)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        scheduler.step()

        manager = CheckpointManager(tmp_path)
        checkpoint_dir = manager.save_checkpoint(
            step=1, model=model, optimizer=optimizer, scheduler=scheduler
        )

        # Load into fresh components
        model2, optimizer2, scheduler2 = _make_training_components()
        manager.load_checkpoint(checkpoint_dir, model2, optimizer2, scheduler2)

        # Compare optimizer states
        orig_state = optimizer.state_dict()
        loaded_state = optimizer2.state_dict()

        assert orig_state["param_groups"] == loaded_state["param_groups"]
        for key in orig_state["state"]:
            for k, v in orig_state["state"][key].items():
                if isinstance(v, torch.Tensor):
                    assert torch.equal(v, loaded_state["state"][key][k])
                else:
                    assert v == loaded_state["state"][key][k]

    def test_load_round_trip_model_state(self, tmp_path: Path) -> None:
        """save then load produces identical model parameters."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        checkpoint_dir = manager.save_checkpoint(
            step=1, model=model, optimizer=optimizer, scheduler=scheduler
        )

        model2, optimizer2, scheduler2 = _make_training_components()
        manager.load_checkpoint(checkpoint_dir, model2, optimizer2, scheduler2)

        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)

    def test_load_missing_files_raises_checkpoint_error(self, tmp_path: Path) -> None:
        """load_checkpoint raises CheckpointError for missing files."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        # Create a checkpoint dir with missing files
        checkpoint_dir = tmp_path / "step_000100"
        checkpoint_dir.mkdir()
        (checkpoint_dir / "model.pt").touch()
        # Missing optimizer.pt, scheduler.pt, meta.json

        with pytest.raises(CheckpointError, match="missing files"):
            manager.load_checkpoint(checkpoint_dir, model, optimizer, scheduler)

    def test_load_corrupted_meta_raises_checkpoint_error(self, tmp_path: Path) -> None:
        """load_checkpoint raises CheckpointError for corrupted meta.json."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        # Save a valid checkpoint first
        checkpoint_dir = manager.save_checkpoint(
            step=1, model=model, optimizer=optimizer, scheduler=scheduler
        )

        # Corrupt meta.json
        with open(checkpoint_dir / "meta.json", "w") as f:
            f.write("not valid json{{{")

        model2, optimizer2, scheduler2 = _make_training_components()
        with pytest.raises(CheckpointError, match="Failed to load checkpoint"):
            manager.load_checkpoint(checkpoint_dir, model2, optimizer2, scheduler2)


class TestGetLatestCheckpoint:
    """Tests for get_latest_checkpoint."""

    def test_returns_none_when_no_checkpoints(self, tmp_path: Path) -> None:
        """get_latest_checkpoint returns None if output_dir has no checkpoints."""
        manager = CheckpointManager(tmp_path)
        assert manager.get_latest_checkpoint() is None

    def test_returns_none_when_dir_does_not_exist(self, tmp_path: Path) -> None:
        """get_latest_checkpoint returns None if output_dir doesn't exist."""
        manager = CheckpointManager(tmp_path / "nonexistent")
        assert manager.get_latest_checkpoint() is None

    def test_finds_most_recent_checkpoint(self, tmp_path: Path) -> None:
        """get_latest_checkpoint returns the directory with highest step number."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        manager.save_checkpoint(step=1000, model=model, optimizer=optimizer, scheduler=scheduler)
        manager.save_checkpoint(step=3000, model=model, optimizer=optimizer, scheduler=scheduler)
        manager.save_checkpoint(step=2000, model=model, optimizer=optimizer, scheduler=scheduler)

        latest = manager.get_latest_checkpoint()
        assert latest is not None
        assert latest.name == "step_003000"

    def test_ignores_non_checkpoint_directories(self, tmp_path: Path) -> None:
        """get_latest_checkpoint ignores directories not matching step_NNNNNN."""
        model, optimizer, scheduler = _make_training_components()
        manager = CheckpointManager(tmp_path)

        manager.save_checkpoint(step=500, model=model, optimizer=optimizer, scheduler=scheduler)

        # Create some non-checkpoint directories
        (tmp_path / "logs").mkdir()
        (tmp_path / "best").mkdir()
        (tmp_path / "step_invalid").mkdir()

        latest = manager.get_latest_checkpoint()
        assert latest is not None
        assert latest.name == "step_000500"
