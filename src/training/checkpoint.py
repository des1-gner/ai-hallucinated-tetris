"""Checkpoint management for the training pipeline.

Handles saving and loading of model, optimizer, scheduler state,
and training metadata to support training resumption.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class CheckpointError(Exception):
    """Raised when checkpoint operations fail."""

    pass


class CheckpointManager:
    """Handles saving and loading of training checkpoints.

    Checkpoints are saved as directories containing:
    - model.pt: model state dict
    - optimizer.pt: optimizer state dict
    - scheduler.pt: scheduler state dict
    - meta.json: step count, config, timestamp
    """

    def __init__(self, output_dir: Path) -> None:
        """Initialize the checkpoint manager.

        Args:
            output_dir: Base directory where checkpoint subdirectories are created.
        """
        self.output_dir = Path(output_dir)

    def save_checkpoint(
        self,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        config: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save checkpoint to output_dir/step_{step:06d}/.

        Files saved:
        - model.pt: model state dict
        - optimizer.pt: optimizer state dict
        - scheduler.pt: scheduler state dict
        - meta.json: step count, config, timestamp

        Retries once on write failure. Raises CheckpointError if still failing.

        Args:
            step: Current training step number.
            model: The model to checkpoint.
            optimizer: The optimizer to checkpoint.
            scheduler: The LR scheduler to checkpoint.
            config: Optional config dict to store in meta.json.

        Returns:
            Path to the checkpoint directory.

        Raises:
            CheckpointError: If checkpoint cannot be saved after retry.
        """
        checkpoint_dir = self.output_dir / f"step_{step:06d}"

        for attempt in range(2):
            try:
                checkpoint_dir.mkdir(parents=True, exist_ok=True)

                torch.save(model.state_dict(), checkpoint_dir / "model.pt")
                torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
                torch.save(scheduler.state_dict(), checkpoint_dir / "scheduler.pt")

                meta = {
                    "step": step,
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "config": config or {},
                }
                with open(checkpoint_dir / "meta.json", "w") as f:
                    json.dump(meta, f, indent=2)

                logger.info(f"Checkpoint saved at step {step} to {checkpoint_dir}")
                return checkpoint_dir

            except (OSError, IOError, RuntimeError) as e:
                if attempt == 0:
                    logger.warning(
                        f"Checkpoint save failed (attempt 1), retrying: {e}"
                    )
                    continue
                else:
                    raise CheckpointError(
                        f"Failed to save checkpoint at step {step} after 2 attempts: {e}"
                    ) from e

        # Should not reach here, but satisfy type checker
        raise CheckpointError(f"Failed to save checkpoint at step {step}")  # pragma: no cover

    def load_checkpoint(
        self,
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
    ) -> int:
        """Load checkpoint and restore all state.

        Args:
            path: Path to the checkpoint directory.
            model: The model to restore state into.
            optimizer: The optimizer to restore state into.
            scheduler: The LR scheduler to restore state into.

        Returns:
            The step count from the checkpoint.

        Raises:
            CheckpointError: If checkpoint is corrupted or missing files.
        """
        path = Path(path)

        required_files = ["model.pt", "optimizer.pt", "scheduler.pt", "meta.json"]
        missing = [f for f in required_files if not (path / f).exists()]
        if missing:
            raise CheckpointError(
                f"Checkpoint at {path} is missing files: {missing}"
            )

        try:
            model_state = torch.load(
                path / "model.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(model_state)

            optimizer_state = torch.load(
                path / "optimizer.pt", map_location="cpu", weights_only=True
            )
            optimizer.load_state_dict(optimizer_state)

            scheduler_state = torch.load(
                path / "scheduler.pt", map_location="cpu", weights_only=True
            )
            scheduler.load_state_dict(scheduler_state)

            with open(path / "meta.json", "r") as f:
                meta = json.load(f)

            step = meta["step"]
            logger.info(f"Checkpoint loaded from {path} at step {step}")
            return step

        except (RuntimeError, KeyError, json.JSONDecodeError, ValueError) as e:
            raise CheckpointError(
                f"Failed to load checkpoint from {path}: {e}"
            ) from e

    def get_latest_checkpoint(self) -> Optional[Path]:
        """Find the most recent checkpoint in output_dir.

        Looks for directories matching the pattern step_NNNNNN and returns
        the one with the highest step number.

        Returns:
            Path to the latest checkpoint directory, or None if no checkpoints exist.
        """
        if not self.output_dir.exists():
            return None

        checkpoint_dirs = []
        for d in self.output_dir.iterdir():
            if d.is_dir() and d.name.startswith("step_"):
                try:
                    step_num = int(d.name.split("_", 1)[1])
                    checkpoint_dirs.append((step_num, d))
                except (ValueError, IndexError):
                    continue

        if not checkpoint_dirs:
            return None

        # Return the directory with the highest step number
        checkpoint_dirs.sort(key=lambda x: x[0])
        return checkpoint_dirs[-1][1]
