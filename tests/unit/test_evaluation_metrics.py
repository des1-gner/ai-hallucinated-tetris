"""Unit tests for EvaluationPipeline metrics.

Tests cover:
1. FID returns a non-negative float
2. LPIPS returns a float in [0, 1] range
3. generate_report produces all required fields
4. Report JSON is saved correctly
"""

import json
import uuid
from pathlib import Path
from typing import List
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from src.data_models import Action, EvalConfig, EvaluationReport, GameSession
from src.evaluation.metrics import EvaluationPipeline


@pytest.fixture
def eval_config() -> EvalConfig:
    """Create a minimal EvalConfig for testing."""
    return EvalConfig(
        min_test_frames=10,
        min_sessions=2,
        min_frames_per_session=5,
        piece_classifier_accuracy_threshold=0.95,
    )


@pytest.fixture
def pipeline(eval_config: EvalConfig) -> EvaluationPipeline:
    """Create an EvaluationPipeline instance for testing."""
    return EvaluationPipeline(config=eval_config)


@pytest.fixture
def random_frames(count: int = 20) -> List[np.ndarray]:
    """Generate random 256x256x3 uint8 frames."""
    rng = np.random.default_rng(42)
    return [rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8) for _ in range(count)]


@pytest.fixture
def similar_frames() -> List[np.ndarray]:
    """Generate frames that are similar to each other (low variation)."""
    rng = np.random.default_rng(123)
    base = rng.integers(50, 200, size=(256, 256, 3), dtype=np.uint8)
    frames = []
    for _ in range(20):
        noise = rng.integers(-5, 6, size=(256, 256, 3), dtype=np.int16)
        frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frames.append(frame)
    return frames


@pytest.fixture
def sample_sessions() -> List[GameSession]:
    """Create sample GameSession objects for testing."""
    sessions = []
    for _ in range(3):
        session = GameSession(
            session_id=str(uuid.uuid4()),
            actions=[Action.NO_OP] * 10,
            timestamps=["2024-01-01T00:00:00Z"] * 10,
            frame_paths=[Path(f"frames/{i}.png") for i in range(10)],
            random_seed=42,
            initial_frame_buffer=[Path(f"init/{i}.png") for i in range(4)],
        )
        sessions.append(session)
    return sessions


class TestComputeFID:
    """Tests for compute_fid method."""

    def test_fid_returns_non_negative_float(self, pipeline: EvaluationPipeline) -> None:
        """FID should always return a non-negative float value."""
        rng = np.random.default_rng(1)
        generated = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]
        real = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]

        fid = pipeline.compute_fid(generated, real)

        assert isinstance(fid, float)
        assert fid >= 0.0

    def test_fid_identical_distributions_near_zero(self, pipeline: EvaluationPipeline) -> None:
        """FID between identical distributions should be near zero."""
        rng = np.random.default_rng(7)
        frames = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(30)]

        fid = pipeline.compute_fid(frames, frames)

        assert fid < 1e-6

    def test_fid_different_distributions_positive(self, pipeline: EvaluationPipeline) -> None:
        """FID between clearly different distributions should be positive."""
        # Dark frames vs bright frames
        dark = [np.zeros((256, 256, 3), dtype=np.uint8) + 10 for _ in range(15)]
        bright = [np.ones((256, 256, 3), dtype=np.uint8) * 245 for _ in range(15)]

        # Add small random variations so covariance isn't singular
        rng = np.random.default_rng(99)
        dark = [f + rng.integers(0, 5, f.shape, dtype=np.uint8) for f in dark]
        bright = [f - rng.integers(0, 5, f.shape, dtype=np.uint8) for f in bright]

        fid = pipeline.compute_fid(dark, bright)

        assert fid > 0.0

    def test_fid_raises_on_empty_input(self, pipeline: EvaluationPipeline) -> None:
        """FID should raise ValueError when given empty frame lists."""
        with pytest.raises(ValueError):
            pipeline.compute_fid([], [np.zeros((256, 256, 3), dtype=np.uint8)])

        with pytest.raises(ValueError):
            pipeline.compute_fid([np.zeros((256, 256, 3), dtype=np.uint8)], [])


class TestComputeLPIPS:
    """Tests for compute_lpips method."""

    def test_lpips_returns_float_in_valid_range(self, pipeline: EvaluationPipeline) -> None:
        """LPIPS should return a float in [0, 1] range for normalized images."""
        rng = np.random.default_rng(42)
        # Create sequences with moderate variation
        sequences = []
        for _ in range(2):
            base = rng.integers(50, 200, (256, 256, 3), dtype=np.uint8)
            seq = [base]
            for _ in range(4):
                noise = rng.integers(-20, 21, (256, 256, 3), dtype=np.int16)
                frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                seq.append(frame)
            sequences.append(seq)

        lpips_score = pipeline.compute_lpips(sequences)

        assert isinstance(lpips_score, float)
        assert 0.0 <= lpips_score <= 1.0

    def test_lpips_identical_frames_near_zero(self, pipeline: EvaluationPipeline) -> None:
        """LPIPS between identical consecutive frames should be near zero."""
        frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        sequences = [[frame, frame, frame]]

        lpips_score = pipeline.compute_lpips(sequences)

        assert lpips_score < 0.01

    def test_lpips_raises_on_no_pairs(self, pipeline: EvaluationPipeline) -> None:
        """LPIPS should raise ValueError when no consecutive pairs exist."""
        # Sequences with single frames only
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        sequences = [[frame]]

        with pytest.raises(ValueError):
            pipeline.compute_lpips(sequences)


class TestComputePieceIdentity:
    """Tests for compute_piece_identity stub."""

    def test_piece_identity_returns_placeholder(
        self, pipeline: EvaluationPipeline, sample_sessions: List[GameSession]
    ) -> None:
        """Stub should return -1.0 placeholder value."""
        result = pipeline.compute_piece_identity(sample_sessions)
        assert result == -1.0


class TestComputeLineClearAccuracy:
    """Tests for compute_line_clear_accuracy stub."""

    def test_line_clear_accuracy_returns_placeholder(
        self, pipeline: EvaluationPipeline, sample_sessions: List[GameSession]
    ) -> None:
        """Stub should return -1.0 placeholder value."""
        result = pipeline.compute_line_clear_accuracy(sample_sessions)
        assert result == -1.0


class TestGenerateReport:
    """Tests for generate_report method."""

    def test_report_has_all_required_fields(
        self,
        pipeline: EvaluationPipeline,
        sample_sessions: List[GameSession],
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """generate_report should produce an EvaluationReport with all fields populated."""
        monkeypatch.chdir(tmp_path)

        rng = np.random.default_rng(55)
        generated = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]
        real = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]

        report = pipeline.generate_report(
            checkpoint_id="ckpt_001",
            generated_frames=generated,
            real_frames=real,
            sessions=sample_sessions,
        )

        assert isinstance(report, EvaluationReport)
        assert report.checkpoint_id == "ckpt_001"
        assert isinstance(report.fid_score, float)
        assert report.fid_score >= 0.0
        assert isinstance(report.lpips_mean, float)
        assert isinstance(report.piece_identity_accuracy, float)
        assert isinstance(report.line_clear_accuracy, float)
        assert report.num_sessions_evaluated == len(sample_sessions)
        assert report.num_frames_evaluated == len(generated)

    def test_report_json_saved_correctly(
        self,
        pipeline: EvaluationPipeline,
        sample_sessions: List[GameSession],
        tmp_path: Path,
        monkeypatch,
    ) -> None:
        """generate_report should save a valid JSON file to evaluations/ directory."""
        monkeypatch.chdir(tmp_path)

        rng = np.random.default_rng(77)
        generated = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]
        real = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(15)]

        checkpoint_id = "test_checkpoint_42"
        pipeline.generate_report(
            checkpoint_id=checkpoint_id,
            generated_frames=generated,
            real_frames=real,
            sessions=sample_sessions,
        )

        # Verify JSON file exists
        json_path = tmp_path / "evaluations" / f"eval_{checkpoint_id}.json"
        assert json_path.exists()

        # Verify JSON content
        with open(json_path) as f:
            data = json.load(f)

        assert data["checkpoint_id"] == checkpoint_id
        assert "fid_score" in data
        assert "lpips_mean" in data
        assert "piece_identity_accuracy" in data
        assert "line_clear_accuracy" in data
        assert "num_sessions_evaluated" in data
        assert "num_frames_evaluated" in data
        assert "game_over_fid_score" in data
        assert data["fid_score"] >= 0.0
        assert data["num_sessions_evaluated"] == len(sample_sessions)
        assert data["num_frames_evaluated"] == len(generated)
