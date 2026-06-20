"""Unit tests for the deterministic frame renderer."""

import numpy as np
import pytest

from src.data_engine.renderer import render
from src.data_models import GameState, PieceType


def _make_empty_state() -> GameState:
    """Create a minimal valid GameState with an empty board."""
    return GameState(
        board=np.zeros((20, 10), dtype=np.int8),
        active_piece=PieceType.T,
        active_position=(0, 3),
        active_rotation=0,
        next_piece=PieceType.I,
        score=0,
        level=1,
        lines_cleared=0,
        is_game_over=False,
    )


def _make_state_with_pieces() -> GameState:
    """Create a GameState with some pieces on the board."""
    board = np.zeros((20, 10), dtype=np.int8)
    # Place some cells (simulating placed pieces)
    board[19, 0:4] = 1  # I piece cells at bottom
    board[18, 3:7] = 5  # Z piece cells above
    board[17, 5:8] = 7  # L piece cells
    return GameState(
        board=board,
        active_piece=PieceType.S,
        active_position=(2, 4),
        active_rotation=0,
        next_piece=PieceType.J,
        score=1500,
        level=3,
        lines_cleared=12,
        is_game_over=False,
    )


class TestRendererOutput:
    """Tests for render output shape and type."""

    def test_output_shape_is_256x256x3(self):
        """Output must be exactly (256, 256, 3)."""
        state = _make_empty_state()
        frame = render(state)
        assert frame.shape == (256, 256, 3)

    def test_output_dtype_is_uint8(self):
        """Output must be uint8."""
        state = _make_empty_state()
        frame = render(state)
        assert frame.dtype == np.uint8

    def test_output_shape_with_pieces(self):
        """Output shape is correct even with a complex board state."""
        state = _make_state_with_pieces()
        frame = render(state)
        assert frame.shape == (256, 256, 3)
        assert frame.dtype == np.uint8


class TestRendererDeterminism:
    """Tests that rendering is fully deterministic."""

    def test_same_state_produces_identical_output(self):
        """Rendering the same state twice must produce byte-identical frames."""
        state = _make_empty_state()
        frame1 = render(state)
        frame2 = render(state)
        np.testing.assert_array_equal(frame1, frame2)

    def test_determinism_with_pieces_on_board(self):
        """Determinism holds with a complex board state."""
        state = _make_state_with_pieces()
        frame1 = render(state)
        frame2 = render(state)
        np.testing.assert_array_equal(frame1, frame2)

    def test_determinism_across_many_calls(self):
        """Rendering 10 times must always produce the same frame."""
        state = _make_state_with_pieces()
        reference = render(state)
        for _ in range(10):
            frame = render(state)
            np.testing.assert_array_equal(frame, reference)


class TestRendererDifferentiation:
    """Tests that different states produce different output."""

    def test_different_scores_produce_different_output(self):
        """Frames should differ when the score differs."""
        state1 = _make_empty_state()
        state2 = _make_empty_state()
        state2.score = 999
        frame1 = render(state1)
        frame2 = render(state2)
        assert not np.array_equal(frame1, frame2)

    def test_different_boards_produce_different_output(self):
        """Frames should differ when the board differs."""
        state1 = _make_empty_state()
        state2 = _make_empty_state()
        state2.board = state2.board.copy()
        state2.board[19, 0] = 3  # Place a T piece cell
        frame1 = render(state1)
        frame2 = render(state2)
        assert not np.array_equal(frame1, frame2)

    def test_different_active_piece_position_produces_different_output(self):
        """Frames should differ when active piece position differs."""
        state1 = _make_empty_state()
        state2 = _make_empty_state()
        state2.active_position = (5, 3)
        frame1 = render(state1)
        frame2 = render(state2)
        assert not np.array_equal(frame1, frame2)

    def test_different_next_piece_produces_different_output(self):
        """Frames should differ when next piece differs."""
        state1 = _make_empty_state()
        state2 = _make_empty_state()
        state2.next_piece = PieceType.Z
        frame1 = render(state1)
        frame2 = render(state2)
        assert not np.array_equal(frame1, frame2)

    def test_different_level_produces_different_output(self):
        """Frames should differ when level differs."""
        state1 = _make_empty_state()
        state2 = _make_empty_state()
        state2.level = 7
        frame1 = render(state1)
        frame2 = render(state2)
        assert not np.array_equal(frame1, frame2)


class TestRendererContent:
    """Tests for correct rendering content."""

    def test_empty_board_has_grid_lines(self):
        """An empty board should still have grid line pixels (non-zero)."""
        state = _make_empty_state()
        frame = render(state)
        # The frame should not be all black (grid lines, border, text exist)
        assert frame.sum() > 0

    def test_placed_piece_colors_are_correct(self):
        """Placed piece cell value 1 (I piece) should render as cyan."""
        board = np.zeros((20, 10), dtype=np.int8)
        board[10, 5] = 1  # I piece cell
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
        frame = render(state)
        # The I piece cell at row 10, col 5 should have cyan pixels
        # Cell interior starts at: x = 4 + 5*16 + 1 = 85, y = 28 + 10*10 + 1 = 129
        # Check a pixel inside the cell
        pixel = frame[130, 86]  # y=130, x=86 (inside cell)
        # Should be cyan (0, 240, 240)
        assert pixel[0] == 0
        assert pixel[1] == 240
        assert pixel[2] == 240

    def test_active_piece_is_rendered(self):
        """The active piece should appear on the frame."""
        # Render with piece at a known location
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.O,  # 2x2 block
            active_position=(10, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        frame = render(state)
        # O piece color is yellow (240, 240, 0), cell value = 2
        # O piece at (10, 4): cells are (10,4), (10,5), (11,4), (11,5)
        # Cell (10, 4): x = 4 + 4*16 + 1 = 69, y = 28 + 10*10 + 1 = 129
        pixel = frame[129, 69]
        assert pixel[0] == 240
        assert pixel[1] == 240
        assert pixel[2] == 0
