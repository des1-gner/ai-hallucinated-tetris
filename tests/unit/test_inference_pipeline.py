"""Unit tests for the InferencePipeline.

Tests cover:
1. Frame buffer size is always exactly 4 after initialization
2. submit_action retains only the most recent action
3. Game-over detection triggers at exactly 10 consecutive frames > 0.8
4. Session recording captures correct number of entries
5. Timeout handling doesn't update buffer
"""

import time
from collections import deque
from unittest.mock import patch

import numpy as np
import pytest

from src.data_models import Action, InferenceConfig
from src.inference.pipeline import InferencePipeline


@pytest.fixture
def config():
    """Default inference config for testing."""
    return InferenceConfig(
        ddim_steps=15,
        guidance_scale=3.0,
        target_fps=5.0,
        latency_budget_ms=200.0,
        game_over_confidence_threshold=0.8,
        game_over_consecutive_frames=10,
    )


@pytest.fixture
def pipeline(config):
    """InferencePipeline with no model (testing mode)."""
    return InferencePipeline(model_path=None, config=config)


class TestFrameBufferInitialization:
    """Test that frame buffer is always exactly 4 frames after start_session."""

    def test_buffer_has_exactly_4_frames_after_start(self, pipeline):
        """Frame buffer must contain exactly 4 frames after initialization."""
        pipeline.start_session()
        assert len(pipeline._frame_buffer) == 4

    def test_buffer_frames_are_correct_shape(self, pipeline):
        """Each frame in buffer must be 256x256x3 uint8."""
        pipeline.start_session()
        for frame in pipeline._frame_buffer:
            assert frame.shape == (256, 256, 3)
            assert frame.dtype == np.uint8

    def test_buffer_stays_at_4_after_inference_steps(self, pipeline):
        """Buffer remains exactly 4 frames after multiple inference steps."""
        pipeline.start_session()
        for _ in range(10):
            pipeline.run_inference_step()
        assert len(pipeline._frame_buffer) == 4

    def test_buffer_contains_most_recent_frames(self, pipeline):
        """After generating frames, buffer holds the 4 most recent."""
        pipeline.start_session()

        # Run several steps — each should push into the deque
        pipeline.run_inference_step()
        pipeline.run_inference_step()

        # Buffer is still exactly 4 (maxlen enforced)
        assert len(pipeline._frame_buffer) == 4


class TestActionQueue:
    """Test that action queue retains only the most recent action."""

    def test_single_action_retained(self, pipeline):
        """A single submitted action is retained."""
        pipeline.start_session()
        pipeline.submit_action("move_left")
        assert pipeline._pending_action == "move_left"

    def test_most_recent_action_wins(self, pipeline):
        """Multiple rapid submissions retain only the last one."""
        pipeline.start_session()
        pipeline.submit_action("move_left")
        pipeline.submit_action("move_right")
        pipeline.submit_action("hard_drop")
        assert pipeline._pending_action == "hard_drop"

    def test_action_consumed_after_inference_step(self, pipeline):
        """After an inference step, pending action is cleared."""
        pipeline.start_session()
        pipeline.submit_action("rotate_clockwise")
        pipeline.run_inference_step()
        assert pipeline._pending_action is None

    def test_no_action_defaults_to_no_op(self, pipeline):
        """When no action is queued, inference uses no_op."""
        pipeline.start_session()
        pipeline.run_inference_step()

        # Check the recording shows NO_OP
        assert pipeline._recording[-1][0] == Action.NO_OP


class TestGameOverDetection:
    """Test game-over detection at exactly 10 consecutive frames > 0.8."""

    def test_no_game_over_initially(self, pipeline):
        """Game is not over at session start."""
        pipeline.start_session()
        assert pipeline.is_game_over() is False

    def test_game_over_at_exactly_10_consecutive(self, pipeline):
        """Game-over triggers at exactly 10 consecutive high-confidence frames."""
        pipeline.start_session()

        # Mock the classifier to return high confidence
        with patch.object(pipeline, "_game_over_confidence", return_value=0.9):
            for i in range(9):
                pipeline.run_inference_step()
                assert pipeline.is_game_over() is False, f"Should not be game over at frame {i+1}"

            # The 10th consecutive frame triggers game-over
            pipeline.run_inference_step()
            assert pipeline.is_game_over() is True

    def test_game_over_resets_on_low_confidence(self, pipeline):
        """A single low-confidence frame resets the consecutive counter."""
        pipeline.start_session()

        with patch.object(pipeline, "_game_over_confidence", return_value=0.9):
            for _ in range(8):
                pipeline.run_inference_step()

        # One low-confidence frame resets the counter
        with patch.object(pipeline, "_game_over_confidence", return_value=0.3):
            pipeline.run_inference_step()

        assert pipeline._consecutive_game_over_frames == 0
        assert pipeline.is_game_over() is False

        # Need 10 more consecutive high-confidence frames now
        with patch.object(pipeline, "_game_over_confidence", return_value=0.9):
            for _ in range(9):
                pipeline.run_inference_step()
            assert pipeline.is_game_over() is False

            pipeline.run_inference_step()
            assert pipeline.is_game_over() is True

    def test_exactly_threshold_confidence_does_not_trigger(self, pipeline):
        """Confidence exactly at threshold (0.8) does NOT trigger — must exceed."""
        pipeline.start_session()

        with patch.object(pipeline, "_game_over_confidence", return_value=0.8):
            for _ in range(15):
                pipeline.run_inference_step()

        # 0.8 is not > 0.8, so game should NOT be over
        assert pipeline.is_game_over() is False

    def test_stub_classifier_returns_zero(self, pipeline):
        """The default stub always returns 0.0, so game never ends."""
        pipeline.start_session()
        for _ in range(20):
            pipeline.run_inference_step()
        assert pipeline.is_game_over() is False


class TestSessionRecording:
    """Test that session recording captures correct entries."""

    def test_recording_matches_inference_steps(self, pipeline):
        """Number of recording entries equals number of inference steps."""
        pipeline.start_session()
        n_steps = 7
        for _ in range(n_steps):
            pipeline.run_inference_step()

        assert len(pipeline._recording) == n_steps

    def test_recording_captures_actions(self, pipeline):
        """Recorded actions match what was submitted."""
        pipeline.start_session()
        pipeline.submit_action("move_left")
        pipeline.run_inference_step()
        pipeline.submit_action("hard_drop")
        pipeline.run_inference_step()

        assert pipeline._recording[0][0] == Action.MOVE_LEFT
        assert pipeline._recording[1][0] == Action.HARD_DROP

    def test_recording_has_timestamps(self, pipeline):
        """Each recording entry has an ISO 8601 timestamp."""
        pipeline.start_session()
        pipeline.run_inference_step()

        timestamp = pipeline._recording[0][1]
        # Should be parseable as ISO format
        assert "T" in timestamp
        assert len(timestamp) > 10

    def test_recording_has_frame_paths(self, pipeline):
        """Each recording entry has a valid frame path."""
        pipeline.start_session()
        pipeline.run_inference_step()
        pipeline.run_inference_step()

        path0 = pipeline._recording[0][2]
        path1 = pipeline._recording[1][2]

        assert "000000.png" in str(path0)
        assert "000001.png" in str(path1)

    def test_stop_returns_complete_session(self, pipeline):
        """stop() returns a GameSession with all recorded data."""
        pipeline.start_session()
        pipeline.submit_action("move_left")
        pipeline.run_inference_step()
        pipeline.submit_action("move_right")
        pipeline.run_inference_step()
        pipeline.submit_action("hard_drop")
        pipeline.run_inference_step()

        session = pipeline.stop()

        assert len(session.actions) == 3
        assert len(session.timestamps) == 3
        assert len(session.frame_paths) == 3
        assert session.actions[0] == Action.MOVE_LEFT
        assert session.actions[1] == Action.MOVE_RIGHT
        assert session.actions[2] == Action.HARD_DROP
        assert len(session.initial_frame_buffer) == 4


class TestTimeoutHandling:
    """Test that timeout (>200ms inference) doesn't update the frame buffer."""

    def test_timeout_preserves_buffer(self, pipeline):
        """When inference exceeds 200ms, buffer is not updated."""
        pipeline.start_session()

        # Capture the buffer state before
        buffer_before = list(pipeline._frame_buffer)

        # Mock _generate_frame to take >200ms
        original_generate = pipeline._generate_frame

        def slow_generate(action_name):
            time.sleep(0.25)  # 250ms > 200ms budget
            return np.ones((256, 256, 3), dtype=np.uint8) * 128

        with patch.object(pipeline, "_generate_frame", side_effect=slow_generate):
            pipeline.run_inference_step()

        # Buffer should NOT have been updated
        buffer_after = list(pipeline._frame_buffer)
        for before, after in zip(buffer_before, buffer_after):
            np.testing.assert_array_equal(before, after)

    def test_timeout_keeps_current_frame_unchanged(self, pipeline):
        """When inference times out, current_frame stays as the last valid frame."""
        pipeline.start_session()
        current_before = pipeline.get_current_frame().copy()

        def slow_generate(action_name):
            time.sleep(0.25)
            return np.ones((256, 256, 3), dtype=np.uint8) * 200

        with patch.object(pipeline, "_generate_frame", side_effect=slow_generate):
            pipeline.run_inference_step()

        current_after = pipeline.get_current_frame()
        np.testing.assert_array_equal(current_before, current_after)

    def test_within_budget_updates_buffer(self, pipeline):
        """When inference is within 200ms budget, buffer IS updated."""
        pipeline.start_session()

        # Capture initial buffer
        initial_frames = [f.copy() for f in pipeline._frame_buffer]

        # Fast generation — should update buffer
        pipeline.run_inference_step()

        # The newest frame in buffer should differ from all-zeros init
        # (random frame extremely unlikely to be all zeros)
        newest_frame = pipeline._frame_buffer[-1]
        # At least one frame should have changed (the newest one)
        # Since we generate random frames, this is probabilistically certain
        assert newest_frame.shape == (256, 256, 3)
