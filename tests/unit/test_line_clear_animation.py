"""Unit tests for line-clear animation frames (Task 2.6)."""

import numpy as np
import pytest

from src.data_engine.tetris_sim import DataEngine
from src.data_models import Action, GameState, PieceType


class TestLineClearAnimationFrameCount:
    """Test that animation produces exactly 3 frames."""

    def test_single_line_clear_produces_3_frames(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Fill row 19 completely (simulating piece already placed)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        assert len(frames) == 3

    def test_multiple_line_clear_produces_3_frames(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[18, :] = 2
        board[19, :] = 3
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [18, 19])
        assert len(frames) == 3

    def test_tetris_4_lines_produces_3_frames(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[16, :] = 1
        board[17, :] = 2
        board[18, :] = 3
        board[19, :] = 4
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [16, 17, 18, 19])
        assert len(frames) == 3

    def test_no_cleared_rows_produces_empty_list(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [])
        assert len(frames) == 0


class TestLineClearAnimationFrameShape:
    """Test that each frame is 256×256×3 uint8."""

    def test_all_frames_correct_shape(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        for frame in frames:
            assert frame.shape == (256, 256, 3)

    def test_all_frames_correct_dtype(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        for frame in frames:
            assert frame.dtype == np.uint8


class TestLineClearAnimationDeterminism:
    """Test that animation is deterministic."""

    def test_same_input_produces_identical_frames(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        board[18, :] = 2
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=100,
            level=2,
            lines_cleared=5,
            is_game_over=False,
        )
        frames1 = engine.get_line_clear_animation_frames(state, [18, 19])
        frames2 = engine.get_line_clear_animation_frames(state, [18, 19])
        for f1, f2 in zip(frames1, frames2):
            assert np.array_equal(f1, f2)

    def test_different_engines_same_result(self):
        """Two separate engine instances should produce identical animation."""
        engine1 = DataEngine()
        engine2 = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 3
        state = GameState(
            board=board,
            active_piece=PieceType.O,
            active_position=(10, 4),
            active_rotation=0,
            next_piece=PieceType.L,
            score=50,
            level=1,
            lines_cleared=2,
            is_game_over=False,
        )
        frames1 = engine1.get_line_clear_animation_frames(state, [19])
        frames2 = engine2.get_line_clear_animation_frames(state, [19])
        for f1, f2 in zip(frames1, frames2):
            assert np.array_equal(f1, f2)


class TestLineClearAnimationVisualEffect:
    """Test that the animation shows the correct flash/fade effect."""

    def _get_row_pixel_area(self, frame, row):
        """Extract the pixel area for a given board row from the frame."""
        from src.data_engine.renderer import (
            GRID_LEFT,
            GRID_TOP,
            CELL_HEIGHT,
            GRID_RIGHT,
        )
        y_start = GRID_TOP + row * CELL_HEIGHT
        y_end = y_start + CELL_HEIGHT
        return frame[y_start:y_end, GRID_LEFT:GRID_RIGHT]

    def test_frame1_cleared_rows_are_white(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        row_area = self._get_row_pixel_area(frames[0], 19)
        # All pixels in the cleared row area should be white
        assert np.all(row_area == 255)

    def test_frame2_cleared_rows_are_gray(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        row_area = self._get_row_pixel_area(frames[1], 19)
        # All pixels in the cleared row area should be 128 (50% brightness)
        assert np.all(row_area == 128)

    def test_frame3_cleared_rows_are_black(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frames = engine.get_line_clear_animation_frames(state, [19])
        row_area = self._get_row_pixel_area(frames[2], 19)
        # All pixels in the cleared row area should be black
        assert np.all(row_area == 0)

    def test_non_cleared_rows_unchanged_across_frames(self):
        """Rows that are not being cleared should be the same in all animation frames."""
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[19, :] = 1  # Row to clear
        board[15, 0:5] = 2  # Some other content that shouldn't change
        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        from src.data_engine.renderer import render
        base_frame = render(state)
        frames = engine.get_line_clear_animation_frames(state, [19])
        # Row 15 area should be unchanged in all animation frames
        row15_base = self._get_row_pixel_area(base_frame, 15)
        for frame in frames:
            row15_anim = self._get_row_pixel_area(frame, 15)
            assert np.array_equal(row15_base, row15_anim)


class TestStepLineClearMetadata:
    """Test that step() correctly reports cleared rows metadata."""

    def test_step_sets_last_cleared_rows_on_line_clear(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Fill row 19 except cols 4,5 — O piece hard drop at col 4 will complete it
        board[19, :4] = 1
        board[19, 6:] = 1
        # Also fill row 18 partially so it's not cleared
        board[18, :4] = 1
        board[18, 6:] = 1
        state = GameState(
            board=board,
            active_piece=PieceType.O,
            active_position=(0, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        engine.step(Action.HARD_DROP, state)
        # O piece fills (row, 4) and (row, 5) — at bottom it fills rows 18 and 19
        # Row 19 will be complete, row 18 will be complete too
        assert len(engine.last_cleared_rows) >= 1
        assert 19 in engine.last_cleared_rows

    def test_step_clears_last_cleared_rows_when_no_clear(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        # A NO_OP should not result in any line clears
        engine.step(Action.NO_OP, state)
        assert engine.last_cleared_rows == []

    def test_last_cleared_rows_reset_on_engine_reset(self):
        engine = DataEngine()
        # Manually set to check it gets cleared
        engine.last_cleared_rows = [18, 19]
        engine.reset(seed=42)
        assert engine.last_cleared_rows == []
