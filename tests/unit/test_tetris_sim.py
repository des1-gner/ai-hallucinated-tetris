"""Unit tests for the Tetris simulation engine."""

import numpy as np
import pytest

from src.data_engine.tetris_sim import (
    DataEngine,
    PIECE_SHAPES,
    PieceType,
)
from src.data_models import Action, DataEngineConfig, GameState


class TestBoardInitialization:
    """Tests for board initialization via reset()."""

    def test_reset_returns_game_state(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert isinstance(state, GameState)

    def test_reset_board_dimensions(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.board.shape == (20, 10)

    def test_reset_board_empty(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert np.all(state.board == 0)

    def test_reset_board_dtype(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.board.dtype == np.int8

    def test_reset_initial_score(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.score == 0
        assert state.level == 1
        assert state.lines_cleared == 0

    def test_reset_not_game_over(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.is_game_over is False

    def test_reset_valid_active_piece(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.active_piece in list(PieceType)

    def test_reset_valid_next_piece(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.next_piece in list(PieceType)

    def test_reset_initial_rotation(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        assert state.active_rotation == 0

    def test_reset_deterministic_with_seed(self):
        engine1 = DataEngine()
        engine2 = DataEngine()
        state1 = engine1.reset(seed=123)
        state2 = engine2.reset(seed=123)
        assert state1.active_piece == state2.active_piece
        assert state1.next_piece == state2.next_piece


class TestPieceShapes:
    """Tests for tetromino shape definitions."""

    def test_all_pieces_have_4_rotations(self):
        for piece in PieceType:
            assert len(PIECE_SHAPES[piece]) == 4

    def test_all_rotations_have_4_cells(self):
        for piece in PieceType:
            for rotation in range(4):
                assert len(PIECE_SHAPES[piece][rotation]) == 4

    def test_o_piece_same_all_rotations(self):
        shapes = PIECE_SHAPES[PieceType.O]
        for i in range(1, 4):
            assert set(shapes[i]) == set(shapes[0])

    def test_i_piece_horizontal_at_spawn(self):
        # I piece at rotation 0 should be horizontal (all same row)
        shape = PIECE_SHAPES[PieceType.I][0]
        rows = [r for r, c in shape]
        assert len(set(rows)) == 1  # all in same row


class TestCollisionDetection:
    """Tests for collision detection."""

    def test_no_collision_on_empty_board(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # T piece at center should not collide
        assert not engine._collides(board, PieceType.T, (5, 3), 0)

    def test_collision_with_left_wall(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # T piece pushed past left wall
        assert engine._collides(board, PieceType.T, (5, -1), 0)

    def test_collision_with_right_wall(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # T piece at rotation 0 occupies cols offset 0,1,2 so at col 8 -> cols 8,9,10
        assert engine._collides(board, PieceType.T, (5, 8), 0)

    def test_collision_with_bottom(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # T piece at row 19 - rotation 0 occupies rows 0 and 1 offset
        # So at position (19, 3), it would try row 19 and row 20
        assert engine._collides(board, PieceType.T, (19, 3), 0)

    def test_collision_with_placed_piece(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[10, 4] = 1  # Place a block at row 10, col 4
        # T piece at rotation 0 at position (9, 3) has cells at (9,4),(10,3),(10,4),(10,5)
        assert engine._collides(board, PieceType.T, (9, 3), 0)

    def test_no_collision_above_placed_piece(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[15, 4] = 1  # Block at row 15
        # T piece well above the placed piece
        assert not engine._collides(board, PieceType.T, (5, 3), 0)


class TestMovement:
    """Tests for piece movement (left/right)."""

    def test_move_left(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        orig_col = state.active_position[1]
        new_state, _, _ = engine.step(Action.MOVE_LEFT, state)
        assert new_state.active_position[1] == orig_col - 1

    def test_move_right(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        orig_col = state.active_position[1]
        new_state, _, _ = engine.step(Action.MOVE_RIGHT, state)
        assert new_state.active_position[1] == orig_col + 1

    def test_move_left_blocked_by_wall(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        # Move piece to left wall
        # Force piece to be at column 0
        state_at_wall = GameState(
            board=state.board.copy(),
            active_piece=PieceType.O,  # 2 wide
            active_position=(5, 0),
            active_rotation=0,
            next_piece=state.next_piece,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.MOVE_LEFT, state_at_wall)
        # Should not have moved
        assert new_state.active_position[1] == 0

    def test_move_right_blocked_by_wall(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        # O piece is 2 wide (cols 0,1 offset), so at col 8 -> cols 8,9
        state_at_wall = GameState(
            board=state.board.copy(),
            active_piece=PieceType.O,
            active_position=(5, 8),
            active_rotation=0,
            next_piece=state.next_piece,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.MOVE_RIGHT, state_at_wall)
        assert new_state.active_position[1] == 8


class TestRotation:
    """Tests for piece rotation with SRS wall kicks."""

    def test_rotate_cw(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        # Force a T piece in center of board
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(10, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.ROTATE_CW, state)
        assert new_state.active_rotation == 1

    def test_rotate_ccw(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(10, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.ROTATE_CCW, state)
        assert new_state.active_rotation == 3

    def test_rotate_cw_wraps(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(10, 4),
            active_rotation=3,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.ROTATE_CW, state)
        assert new_state.active_rotation == 0

    def test_o_piece_rotation_unchanged(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.O,
            active_position=(10, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.ROTATE_CW, state)
        # O piece rotations are identical so rotation changes but shape is same
        assert new_state.active_rotation == 1


class TestHardDrop:
    """Tests for hard drop mechanic."""

    def test_hard_drop_on_empty_board(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.O,
            active_position=(0, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.HARD_DROP, state)
        # O piece should land at row 18 (occupies rows 18,19)
        # After hard drop, piece is locked and new piece spawns
        # The board should have the O piece at the bottom
        assert new_state.board[18, 4] != 0
        assert new_state.board[18, 5] != 0
        assert new_state.board[19, 4] != 0
        assert new_state.board[19, 5] != 0

    def test_hard_drop_scores_points(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.O,
            active_position=(0, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        new_state, _, _ = engine.step(Action.HARD_DROP, state)
        # O piece drops from row 0 to row 18 = 18 rows * 2 points = 36
        assert new_state.score == 36

    def test_hard_drop_onto_placed_piece(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Place partial blocks at row 15 (not a full row, so no line clear)
        board[15, 0:5] = 1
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
        new_state, _, _ = engine.step(Action.HARD_DROP, state)
        # O piece (2x2) should land at rows 13,14 (above row 15 blocks)
        assert new_state.board[13, 4] != 0
        assert new_state.board[14, 4] != 0


class TestGravity:
    """Tests for gravity mechanics."""

    def test_gravity_drops_piece_after_interval(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        # At level 1, gravity interval is 10 steps
        # Apply 10 no-ops to trigger one gravity drop
        current_state = state
        for _ in range(10):
            current_state, _, _ = engine.step(Action.NO_OP, current_state)

        # Piece should have dropped by 1 row
        assert current_state.active_position[0] == 6

    def test_gravity_locks_piece_at_bottom(self):
        engine = DataEngine()
        # Place T piece near bottom (rotation 0: occupies rows offset 0,1)
        # At position (18, 4): cells at (18,5),(19,4),(19,5),(19,6)
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(18, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        # Apply enough no-ops to trigger gravity
        current_state = state
        for _ in range(10):
            current_state, _, _ = engine.step(Action.NO_OP, current_state)

        # Piece should be locked - new piece should be active
        # After lock, the next_piece becomes active
        assert current_state.active_piece == PieceType.I or np.any(
            current_state.board != 0
        )


class TestLineClear:
    """Tests for line clearing."""

    def test_full_row_is_cleared(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Fill row 19 except one cell
        board[19, :9] = 1
        # Place an O piece that will complete the row
        # O piece at position (18, 8) occupies (18,8),(18,9),(19,8),(19,9)
        # But we need to trigger this through hard drop
        # Simpler: fill row 19 completely and row 18 partially, drop a piece
        board[19, :] = 1  # Full row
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
        new_state, _, _ = engine.step(Action.HARD_DROP, state)
        # Row 19 was full, should be cleared
        # After clearing, the O piece lands and the full row below is removed
        assert new_state.lines_cleared >= 1

    def test_multiple_rows_cleared(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Fill rows 18 and 19
        board[18, :] = 1
        board[19, :] = 1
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
        new_state, _, _ = engine.step(Action.HARD_DROP, state)
        # Both rows 18 and 19 were full, should be cleared
        assert new_state.lines_cleared >= 2

    def test_clear_rows_shifts_above_down(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Place some blocks in row 17
        board[17, 0:3] = 2
        # Fill row 19 completely
        board[19, :] = 1

        cleared = engine._clear_rows(board, [19])
        # Row 17's blocks should now be at row 18
        assert np.all(cleared[18, 0:3] == 2)
        # Top row should be empty
        assert np.all(cleared[0] == 0)


class TestGameOver:
    """Tests for game-over detection."""

    def test_game_over_when_spawn_blocked(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        # Fill the top rows to block spawning
        board[0, :] = 1
        board[1, :] = 1

        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )
        # Hard drop to lock piece and trigger spawn
        new_state, _, is_over = engine.step(Action.HARD_DROP, state)
        assert is_over is True
        assert new_state.is_game_over is True

    def test_game_over_state_preserves_score(self):
        engine = DataEngine()
        board = np.zeros((20, 10), dtype=np.int8)
        board[0, :] = 1
        board[1, :] = 1

        state = GameState(
            board=board,
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.T,
            score=500,
            level=3,
            lines_cleared=20,
            is_game_over=False,
        )
        new_state, _, is_over = engine.step(Action.HARD_DROP, state)
        assert new_state.score >= 500  # Score should be preserved or increased


class TestStepOutput:
    """Tests for step() output format."""

    def test_step_returns_tuple_of_3(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        result = engine.step(Action.NO_OP, state)
        assert len(result) == 3

    def test_step_returns_game_state(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        new_state, _, _ = engine.step(Action.NO_OP, state)
        assert isinstance(new_state, GameState)

    def test_step_returns_frame_shape(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        _, frame, _ = engine.step(Action.NO_OP, state)
        assert frame.shape == (256, 256, 3)
        assert frame.dtype == np.uint8

    def test_step_returns_bool_game_over(self):
        engine = DataEngine()
        state = engine.reset(seed=42)
        _, _, is_over = engine.step(Action.NO_OP, state)
        assert isinstance(is_over, bool)

    def test_step_on_game_over_state_returns_game_over(self):
        engine = DataEngine()
        state = GameState(
            board=np.zeros((20, 10), dtype=np.int8),
            active_piece=PieceType.T,
            active_position=(5, 4),
            active_rotation=0,
            next_piece=PieceType.I,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=True,
        )
        _, _, is_over = engine.step(Action.NO_OP, state)
        assert is_over is True


class TestScoring:
    """Tests for score calculation."""

    def test_single_line_score(self):
        engine = DataEngine()
        score = engine._calculate_line_score(1, 1)
        assert score == 100

    def test_double_line_score(self):
        engine = DataEngine()
        score = engine._calculate_line_score(2, 1)
        assert score == 300

    def test_triple_line_score(self):
        engine = DataEngine()
        score = engine._calculate_line_score(3, 1)
        assert score == 500

    def test_tetris_score(self):
        engine = DataEngine()
        score = engine._calculate_line_score(4, 1)
        assert score == 800

    def test_score_scales_with_level(self):
        engine = DataEngine()
        score_l1 = engine._calculate_line_score(1, 1)
        score_l5 = engine._calculate_line_score(1, 5)
        assert score_l5 == score_l1 * 5

    def test_level_increases_with_lines(self):
        engine = DataEngine()
        assert engine._calculate_level(0) == 1
        assert engine._calculate_level(9) == 1
        assert engine._calculate_level(10) == 2
        assert engine._calculate_level(20) == 3
