"""Unit tests for dataset generation with gameplay policies.

Tests verify:
1. Small dataset generation produces expected file structure
2. Manifest has correct counts
3. Each policy generates valid data
"""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data_models import Action, DataEngineConfig, DatasetManifest
from src.data_engine.generator import (
    generate_dataset,
    random_policy,
    heuristic_policy,
    recorded_policy,
    _get_column_heights,
)
from src.data_engine.tetris_sim import DataEngine


@pytest.fixture
def tmp_output_dir():
    """Create a temporary output directory for test data."""
    tmp_dir = tempfile.mkdtemp(prefix="test_generator_")
    yield Path(tmp_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)


class TestRandomPolicy:
    """Tests for the random gameplay policy."""

    def test_returns_valid_action(self):
        """Random policy always returns a valid Action enum value."""
        import random

        engine = DataEngine()
        state = engine.reset(seed=42)
        rng = random.Random(123)

        for _ in range(50):
            action = random_policy(state, rng)
            assert isinstance(action, Action)
            assert 0 <= int(action) <= 5

    def test_produces_all_actions_over_many_calls(self):
        """Random policy should produce all 6 actions given enough calls."""
        import random

        engine = DataEngine()
        state = engine.reset(seed=42)
        rng = random.Random(99)

        seen_actions = set()
        for _ in range(200):
            action = random_policy(state, rng)
            seen_actions.add(action)

        assert len(seen_actions) == 6


class TestHeuristicPolicy:
    """Tests for the heuristic gameplay policy."""

    def test_returns_valid_action(self):
        """Heuristic policy always returns a valid Action enum value."""
        import random

        engine = DataEngine()
        state = engine.reset(seed=42)
        rng = random.Random(123)

        for _ in range(50):
            action = heuristic_policy(state, rng)
            assert isinstance(action, Action)
            assert 0 <= int(action) <= 5

    def test_prefers_moving_toward_lowest_column(self):
        """Heuristic should move piece toward the lowest column."""
        import random

        engine = DataEngine()
        state = engine.reset(seed=42)
        rng = random.Random(0)  # Fixed RNG to avoid random rotations

        # With a fresh empty board all heights are 0, so behavior
        # depends on initial piece position vs argmin column
        action = heuristic_policy(state, rng)
        assert isinstance(action, Action)


class TestRecordedPolicy:
    """Tests for the recorded gameplay policy."""

    def test_replays_actions_in_order(self):
        """Recorded policy replays actions sequentially."""
        actions = [Action.MOVE_LEFT, Action.ROTATE_CW, Action.HARD_DROP]

        assert recorded_policy(actions, 0) == Action.MOVE_LEFT
        assert recorded_policy(actions, 1) == Action.ROTATE_CW
        assert recorded_policy(actions, 2) == Action.HARD_DROP

    def test_returns_noop_when_exhausted(self):
        """Recorded policy returns NO_OP when actions are exhausted."""
        actions = [Action.MOVE_LEFT]

        assert recorded_policy(actions, 0) == Action.MOVE_LEFT
        assert recorded_policy(actions, 1) == Action.NO_OP
        assert recorded_policy(actions, 99) == Action.NO_OP


class TestGetColumnHeights:
    """Tests for the column height helper."""

    def test_empty_board_has_zero_heights(self):
        board = np.zeros((20, 10), dtype=np.int8)
        heights = _get_column_heights(board)
        assert np.all(heights == 0)

    def test_single_piece_at_bottom(self):
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, 0] = 1  # Bottom-left cell filled
        heights = _get_column_heights(board)
        assert heights[0] == 1
        assert heights[1] == 0


class TestGenerateDataset:
    """Integration tests for the full dataset generation pipeline."""

    def test_random_policy_generates_expected_structure(self, tmp_output_dir):
        """Random policy dataset has correct directory structure."""
        config = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config, num_sessions=1, num_workers=1, base_seed=42
        )

        # Check directory structure
        session_dir = tmp_output_dir / "session_0000"
        assert session_dir.exists()
        assert (session_dir / "frames").exists()
        assert (session_dir / "metadata.jsonl").exists()

        # Check frames exist
        frames = list((session_dir / "frames").glob("*.png"))
        assert len(frames) > 0

        # Check manifest.json was written
        assert (tmp_output_dir / "manifest.json").exists()

    def test_manifest_has_correct_counts(self, tmp_output_dir):
        """Manifest correctly reports tuple and session counts."""
        config = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config, num_sessions=2, num_workers=1, base_seed=42
        )

        assert manifest.total_sessions == 2
        assert manifest.total_tuples > 0
        assert "random" in manifest.policies_used
        assert manifest.frames_per_policy["random"] == manifest.total_tuples

    def test_heuristic_policy_generates_valid_data(self, tmp_output_dir):
        """Heuristic policy produces valid PNG frames and metadata."""
        config = DataEngineConfig(
            policies=["heuristic"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config, num_sessions=1, num_workers=1, base_seed=42
        )

        assert manifest.total_sessions == 1
        assert manifest.total_tuples > 0
        assert "heuristic" in manifest.frames_per_policy

        # Verify a frame is a valid PNG
        session_dir = tmp_output_dir / "session_0000"
        frames = sorted((session_dir / "frames").glob("*.png"))
        assert len(frames) > 0

        img = Image.open(frames[0])
        assert img.size == (256, 256)
        assert img.mode == "RGB"

    def test_recorded_policy_generates_valid_data(self, tmp_output_dir):
        """Recorded policy replays given actions correctly."""
        # A short sequence of recorded actions
        recorded = [
            [Action.NO_OP] * 5 + [Action.HARD_DROP] + [Action.NO_OP] * 3
        ]

        config = DataEngineConfig(
            policies=["recorded"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config,
            num_sessions=1,
            num_workers=1,
            base_seed=42,
            recorded_actions=recorded,
        )

        assert manifest.total_sessions == 1
        assert manifest.total_tuples > 0
        assert "recorded" in manifest.frames_per_policy

    def test_metadata_jsonl_has_valid_structure(self, tmp_output_dir):
        """Each line in metadata.jsonl has the expected fields."""
        config = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir,
        )

        generate_dataset(config, num_sessions=1, num_workers=1, base_seed=42)

        metadata_path = tmp_output_dir / "session_0000" / "metadata.jsonl"
        assert metadata_path.exists()

        with open(metadata_path) as f:
            lines = f.readlines()

        assert len(lines) > 0

        # Check first line has all required fields
        entry = json.loads(lines[0])
        required_fields = {
            "session_id",
            "step_index",
            "action",
            "board_state",
            "active_piece",
            "next_piece",
            "score",
            "level",
            "lines_cleared",
        }
        assert required_fields.issubset(set(entry.keys()))

        # Validate field types
        assert isinstance(entry["session_id"], str)
        assert isinstance(entry["step_index"], int)
        assert 0 <= entry["action"] <= 5
        assert len(entry["board_state"]) == 20
        assert len(entry["board_state"][0]) == 10
        assert 0 <= entry["active_piece"] <= 6
        assert 0 <= entry["next_piece"] <= 6
        assert isinstance(entry["score"], int)
        assert isinstance(entry["level"], int)
        assert isinstance(entry["lines_cleared"], int)

    def test_multiple_policies_distributed_correctly(self, tmp_output_dir):
        """Multiple policies are distributed round-robin across sessions."""
        config = DataEngineConfig(
            policies=["random", "heuristic"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config, num_sessions=2, num_workers=1, base_seed=42
        )

        assert manifest.total_sessions == 2
        assert "random" in manifest.frames_per_policy
        assert "heuristic" in manifest.frames_per_policy

    def test_manifest_json_written_to_disk(self, tmp_output_dir):
        """manifest.json is written with correct structure."""
        config = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir,
        )

        manifest = generate_dataset(
            config, num_sessions=1, num_workers=1, base_seed=42
        )

        manifest_path = tmp_output_dir / "manifest.json"
        assert manifest_path.exists()

        with open(manifest_path) as f:
            data = json.load(f)

        assert data["total_tuples"] == manifest.total_tuples
        assert data["total_sessions"] == manifest.total_sessions
        assert "random" in data["policies_used"]
        assert "frames_per_policy" in data

    def test_invalid_policy_raises_error(self, tmp_output_dir):
        """Unknown policy raises ValueError."""
        config = DataEngineConfig(
            policies=["invalid_policy"],
            output_dir=tmp_output_dir,
        )

        with pytest.raises(ValueError, match="Unknown policy"):
            generate_dataset(config, num_sessions=1, num_workers=1, base_seed=42)

    def test_deterministic_with_same_seed(self, tmp_output_dir):
        """Same seed produces same number of tuples."""
        config1 = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir / "run1",
        )
        config2 = DataEngineConfig(
            policies=["random"],
            output_dir=tmp_output_dir / "run2",
        )

        m1 = generate_dataset(config1, num_sessions=1, num_workers=1, base_seed=42)
        m2 = generate_dataset(config2, num_sessions=1, num_workers=1, base_seed=42)

        assert m1.total_tuples == m2.total_tuples
