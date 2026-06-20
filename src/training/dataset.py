"""Training dataset and dataloader for the Frame_Generator.

Loads training tuples from the file system layout:
    data/training/
    ├── session_0000/
    │   ├── frames/000000.png, 000001.png, ...
    │   └── metadata.jsonl
    ├── session_0001/
    │   └── ...

Each training sample consists of:
- context_frames: 4 consecutive frames (t-3, t-2, t-1, t) concatenated → (12, 256, 256)
- target_frame: The frame at time t → (3, 256, 256)
- action_id: The action taken at time t → scalar int tensor

Requirements: 3.1
"""

import json
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class TetrisFrameDataset(Dataset):
    """PyTorch Dataset for loading Tetris frame training tuples.

    Scans session directories, parses metadata.jsonl, and builds an index
    of valid training tuples. A valid tuple requires 4 prior context frames
    (steps t-4 through t-1) and a target frame at step t.

    Args:
        data_dir: Path to the training data root (containing session_XXXX folders).
        split: Either "train" or "val" to select the data split.
        val_size: Number of tuples to hold out for validation.
        seed: Random seed for reproducible train/val split.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        val_size: int = 5000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.val_size = val_size
        self.seed = seed

        # Build the full index of valid training tuples
        all_tuples = self._build_index()

        # Perform train/val split
        self._tuples = self._split_tuples(all_tuples)

    def _build_index(self) -> List[Tuple[Path, int, int]]:
        """Scan all sessions and build index of valid training tuples.

        A valid tuple is any step t >= 4, requiring frames at steps
        t-4, t-3, t-2, t-1 (context) and t (target).

        Returns:
            List of (session_dir, step_index, action_id) tuples.
        """
        all_tuples: List[Tuple[Path, int, int]] = []

        # Find all session directories (sorted for determinism)
        session_dirs = sorted(
            d for d in self.data_dir.iterdir()
            if d.is_dir() and d.name.startswith("session_")
        )

        for session_dir in session_dirs:
            metadata_path = session_dir / "metadata.jsonl"
            if not metadata_path.exists():
                logger.warning(f"No metadata.jsonl in {session_dir}, skipping")
                continue

            # Parse metadata to get step indices and actions
            steps = self._parse_metadata(metadata_path)
            if not steps:
                continue

            # Build a set of available step indices for quick lookup
            step_indices = {s["step_index"] for s in steps}

            # A valid training tuple requires context frames at t-4, t-3, t-2, t-1
            # and a target frame at t
            for step_info in steps:
                t = step_info["step_index"]
                if t < 4:
                    continue

                # Verify all 4 context frames exist
                context_steps = [t - 4, t - 3, t - 2, t - 1]
                if all(cs in step_indices for cs in context_steps):
                    # Verify frame files exist
                    frames_dir = session_dir / "frames"
                    all_frames_exist = True
                    for cs in context_steps + [t]:
                        frame_path = frames_dir / f"{cs:06d}.png"
                        if not frame_path.exists():
                            all_frames_exist = False
                            break

                    if all_frames_exist:
                        all_tuples.append(
                            (session_dir, t, step_info["action"])
                        )

        return all_tuples

    def _parse_metadata(self, metadata_path: Path) -> List[dict]:
        """Parse a metadata.jsonl file into a list of step records.

        Args:
            metadata_path: Path to the metadata.jsonl file.

        Returns:
            List of dicts with at least 'step_index' and 'action' keys.
        """
        steps = []
        try:
            with open(metadata_path, "r") as f:
                for line_num, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                        if "step_index" in record and "action" in record:
                            steps.append(record)
                        else:
                            logger.warning(
                                f"Missing fields in {metadata_path}:{line_num}"
                            )
                    except json.JSONDecodeError as e:
                        logger.warning(
                            f"Invalid JSON in {metadata_path}:{line_num}: {e}"
                        )
        except OSError as e:
            logger.error(f"Failed to read {metadata_path}: {e}")

        return steps

    def _split_tuples(
        self, all_tuples: List[Tuple[Path, int, int]]
    ) -> List[Tuple[Path, int, int]]:
        """Split tuples into train/val sets deterministically.

        Uses a seeded shuffle to select val_size tuples for validation.
        The rest go to training.

        Args:
            all_tuples: Full list of valid training tuples.

        Returns:
            The subset of tuples for the current split.
        """
        if len(all_tuples) == 0:
            return []

        # Deterministic shuffle with seed
        rng = np.random.default_rng(self.seed)
        indices = np.arange(len(all_tuples))
        rng.shuffle(indices)

        # Clamp val_size to available data
        actual_val_size = min(self.val_size, len(all_tuples))

        if self.split == "val":
            selected_indices = indices[:actual_val_size]
        else:
            selected_indices = indices[actual_val_size:]

        return [all_tuples[i] for i in sorted(selected_indices)]

    def __len__(self) -> int:
        """Return the number of samples in this split."""
        return len(self._tuples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load and return a training sample.

        Args:
            idx: Index into the dataset.

        Returns:
            Tuple of:
                context_frames: (12, 256, 256) float32 tensor in [0, 1]
                target_frame: (3, 256, 256) float32 tensor in [0, 1]
                action_id: scalar int64 tensor
        """
        session_dir, step_t, action_id = self._tuples[idx]
        frames_dir = session_dir / "frames"

        # Load 4 context frames (t-4, t-3, t-2, t-1)
        context_list = []
        for offset in range(4, 0, -1):
            frame_path = frames_dir / f"{step_t - offset:06d}.png"
            frame_tensor = self._load_frame(frame_path)
            context_list.append(frame_tensor)

        # Concatenate context frames along channel dimension → (12, 256, 256)
        context_frames = torch.cat(context_list, dim=0)

        # Load target frame at step t
        target_path = frames_dir / f"{step_t:06d}.png"
        target_frame = self._load_frame(target_path)

        # Action as scalar tensor
        action_tensor = torch.tensor(action_id, dtype=torch.long)

        return context_frames, target_frame, action_tensor

    def _load_frame(self, path: Path) -> torch.Tensor:
        """Load a PNG frame and convert to float32 tensor in [0, 1].

        Args:
            path: Path to the PNG file.

        Returns:
            (3, H, W) float32 tensor with values in [0, 1].
        """
        img = Image.open(path).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        # Convert from (H, W, C) to (C, H, W)
        tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor


def create_dataloader(
    data_dir: Path,
    split: str = "train",
    batch_size: int = 8,
    val_size: int = 5000,
    num_workers: int = 4,
    seed: int = 42,
) -> DataLoader:
    """Create a DataLoader for training or validation.

    Args:
        data_dir: Path to the training data root.
        split: "train" or "val".
        batch_size: Batch size for the dataloader.
        val_size: Number of tuples to hold out for validation.
        num_workers: Number of data loading workers.
        seed: Random seed for reproducible split.

    Returns:
        DataLoader yielding (context_frames, target_frame, action_id) batches.
    """
    dataset = TetrisFrameDataset(
        data_dir=data_dir,
        split=split,
        val_size=val_size,
        seed=seed,
    )

    shuffle = split == "train"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )

    return loader
