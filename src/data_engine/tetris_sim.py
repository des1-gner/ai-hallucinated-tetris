"""Tetris board logic and piece mechanics for Data_Engine.

Implements a full Tetris simulator with:
- 20x10 board stored as numpy int8 array
- All 7 standard tetrominoes with SRS rotation states
- Collision detection (bounds + placed pieces)
- Wall kicks using Super Rotation System (SRS)
- Line clearing with row removal and gravity
- Gravity (piece drops based on level)
- Hard drop (instant placement)
- Game-over detection when new piece cannot spawn
- Line-clear animation frames (3-frame flash/fade effect)
"""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.data_models import (
    Action,
    DataEngineConfig,
    GameState,
    PieceType,
)

# --- Tetromino Shape Definitions ---
# Each piece has 4 rotation states (0, 1, 2, 3).
# Each rotation state is a list of (row, col) offsets relative to the piece origin.
# Using standard SRS orientations.

PIECE_SHAPES: Dict[PieceType, List[List[Tuple[int, int]]]] = {
    PieceType.I: [
        # Rotation 0 (spawn)
        [(0, 0), (0, 1), (0, 2), (0, 3)],
        # Rotation 1 (CW from 0)
        [(0, 2), (1, 2), (2, 2), (3, 2)],
        # Rotation 2
        [(2, 0), (2, 1), (2, 2), (2, 3)],
        # Rotation 3
        [(0, 1), (1, 1), (2, 1), (3, 1)],
    ],
    PieceType.O: [
        # O piece doesn't rotate, all states are the same
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        [(0, 0), (0, 1), (1, 0), (1, 1)],
    ],
    PieceType.T: [
        [(0, 1), (1, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (1, 2), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (2, 1)],
        [(0, 1), (1, 0), (1, 1), (2, 1)],
    ],
    PieceType.S: [
        [(0, 1), (0, 2), (1, 0), (1, 1)],
        [(0, 1), (1, 1), (1, 2), (2, 2)],
        [(1, 1), (1, 2), (2, 0), (2, 1)],
        [(0, 0), (1, 0), (1, 1), (2, 1)],
    ],
    PieceType.Z: [
        [(0, 0), (0, 1), (1, 1), (1, 2)],
        [(0, 2), (1, 1), (1, 2), (2, 1)],
        [(1, 0), (1, 1), (2, 1), (2, 2)],
        [(0, 1), (1, 0), (1, 1), (2, 0)],
    ],
    PieceType.J: [
        [(0, 0), (1, 0), (1, 1), (1, 2)],
        [(0, 1), (0, 2), (1, 1), (2, 1)],
        [(1, 0), (1, 1), (1, 2), (2, 2)],
        [(0, 1), (1, 1), (2, 0), (2, 1)],
    ],
    PieceType.L: [
        [(0, 2), (1, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (2, 2)],
        [(1, 0), (1, 1), (1, 2), (2, 0)],
        [(0, 0), (0, 1), (1, 1), (2, 1)],
    ],
}

# --- SRS Wall Kick Data ---
# Wall kick offsets for J, L, S, T, Z pieces (non-I pieces)
# Format: WALL_KICKS_JLSTZ[(from_rotation, to_rotation)] = list of (row_offset, col_offset)
WALL_KICKS_JLSTZ: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 1): [(0, 0), (0, -1), (-1, -1), (2, 0), (2, -1)],
    (1, 0): [(0, 0), (0, 1), (1, 1), (-2, 0), (-2, 1)],
    (1, 2): [(0, 0), (0, 1), (1, 1), (-2, 0), (-2, 1)],
    (2, 1): [(0, 0), (0, -1), (-1, -1), (2, 0), (2, -1)],
    (2, 3): [(0, 0), (0, 1), (-1, 1), (2, 0), (2, 1)],
    (3, 2): [(0, 0), (0, -1), (1, -1), (-2, 0), (-2, -1)],
    (3, 0): [(0, 0), (0, -1), (1, -1), (-2, 0), (-2, -1)],
    (0, 3): [(0, 0), (0, 1), (-1, 1), (2, 0), (2, 1)],
}

# Wall kick offsets for I piece
WALL_KICKS_I: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 1): [(0, 0), (0, -2), (0, 1), (1, -2), (-2, 1)],
    (1, 0): [(0, 0), (0, 2), (0, -1), (-1, 2), (2, -1)],
    (1, 2): [(0, 0), (0, -1), (0, 2), (-2, -1), (1, 2)],
    (2, 1): [(0, 0), (0, 1), (0, -2), (2, 1), (-1, -2)],
    (2, 3): [(0, 0), (0, 2), (0, -1), (1, 2), (-2, -1)],
    (3, 2): [(0, 0), (0, -2), (0, 1), (-1, -2), (2, 1)],
    (3, 0): [(0, 0), (0, 1), (0, -2), (-2, 1), (1, -2)],
    (0, 3): [(0, 0), (0, -1), (0, 2), (2, -1), (-1, 2)],
}


class DataEngine:
    """Deterministic Tetris simulator for training data generation.

    The board uses a coordinate system where row 0 is the top and row 19 is
    the bottom. Column 0 is the leftmost column.

    Cell values: 0 = empty, 1-7 = piece types (PieceType value + 1).
    """

    def __init__(self, config: Optional[DataEngineConfig] = None) -> None:
        self.config = config or DataEngineConfig()
        self._rng = random.Random()
        self._board_height = self.config.board_height
        self._board_width = self.config.board_width
        self._steps_per_second = self.config.steps_per_second
        self._step_count = 0
        self._gravity_counter = 0
        # Metadata from last step: which rows were cleared (empty list if none)
        self.last_cleared_rows: List[int] = []

    def reset(self, seed: Optional[int] = None) -> GameState:
        """Reset board to empty state, spawn first piece, return initial state."""
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random()

        self._step_count = 0
        self._gravity_counter = 0
        self.last_cleared_rows = []

        board = np.zeros(
            (self._board_height, self._board_width), dtype=np.int8
        )

        # Generate first two pieces
        active_piece = PieceType(self._rng.randint(0, 6))
        next_piece = PieceType(self._rng.randint(0, 6))

        # Spawn position: top-center of board
        spawn_pos = self._get_spawn_position(active_piece)

        state = GameState(
            board=board,
            active_piece=active_piece,
            active_position=spawn_pos,
            active_rotation=0,
            next_piece=next_piece,
            score=0,
            level=1,
            lines_cleared=0,
            is_game_over=False,
        )

        return state

    def step(self, action: Action, state: GameState) -> Tuple[GameState, np.ndarray, bool]:
        """Advance one simulation step.

        Args:
            action: The player action for this step.
            state: The current game state.

        Returns:
            (new_game_state, placeholder_frame_256x256x3_uint8, is_game_over)
        """
        if state.is_game_over:
            # Return placeholder frame for game-over state
            frame = np.zeros((256, 256, 3), dtype=np.uint8)
            return state, frame, True

        self._step_count += 1

        # Copy board to avoid mutating original
        new_board = state.board.copy()
        piece = state.active_piece
        pos = state.active_position
        rotation = state.active_rotation
        score = state.score
        level = state.level
        lines_cleared = state.lines_cleared

        # Process action
        new_pos = pos
        new_rotation = rotation
        piece_locked = False

        if action == Action.MOVE_LEFT:
            candidate = (pos[0], pos[1] - 1)
            if not self._collides(new_board, piece, candidate, rotation):
                new_pos = candidate

        elif action == Action.MOVE_RIGHT:
            candidate = (pos[0], pos[1] + 1)
            if not self._collides(new_board, piece, candidate, rotation):
                new_pos = candidate

        elif action == Action.ROTATE_CW:
            new_rotation_candidate = (rotation + 1) % 4
            kick_result = self._try_wall_kicks(
                new_board, piece, pos, rotation, new_rotation_candidate
            )
            if kick_result is not None:
                new_pos, new_rotation = kick_result

        elif action == Action.ROTATE_CCW:
            new_rotation_candidate = (rotation + 3) % 4  # -1 mod 4
            kick_result = self._try_wall_kicks(
                new_board, piece, pos, rotation, new_rotation_candidate
            )
            if kick_result is not None:
                new_pos, new_rotation = kick_result

        elif action == Action.HARD_DROP:
            # Drop piece to lowest valid position
            drop_pos = self._hard_drop_position(
                new_board, piece, new_pos, new_rotation
            )
            # Score: 2 points per row dropped
            rows_dropped = drop_pos[0] - new_pos[0]
            score += rows_dropped * 2
            new_pos = drop_pos
            piece_locked = True

        # Apply gravity (unless hard-dropped, which already locked)
        if not piece_locked:
            self._gravity_counter += 1
            gravity_interval = self._get_gravity_interval(level)

            if self._gravity_counter >= gravity_interval:
                self._gravity_counter = 0
                gravity_pos = (new_pos[0] + 1, new_pos[1])

                if self._collides(new_board, piece, gravity_pos, new_rotation):
                    # Piece can't move down - lock it
                    piece_locked = True
                else:
                    new_pos = gravity_pos

        # Lock piece and handle line clears
        if piece_locked:
            # Place piece on board
            new_board = self._place_piece(
                new_board, piece, new_pos, new_rotation
            )

            # Check for line clears
            cleared_rows = self._find_full_rows(new_board)
            num_cleared = len(cleared_rows)

            # Store cleared rows metadata for animation use
            self.last_cleared_rows = cleared_rows

            if num_cleared > 0:
                new_board = self._clear_rows(new_board, cleared_rows)
                lines_cleared += num_cleared
                score += self._calculate_line_score(num_cleared, level)
                level = self._calculate_level(lines_cleared)

            # Spawn next piece
            next_piece_type = state.next_piece
            spawn_pos = self._get_spawn_position(next_piece_type)

            # Check game over
            if self._collides(new_board, next_piece_type, spawn_pos, 0):
                # Game over
                new_state = GameState(
                    board=new_board,
                    active_piece=piece,
                    active_position=new_pos,
                    active_rotation=new_rotation,
                    next_piece=state.next_piece,
                    score=score,
                    level=level,
                    lines_cleared=lines_cleared,
                    is_game_over=True,
                )
                frame = np.zeros((256, 256, 3), dtype=np.uint8)
                return new_state, frame, True

            # Generate new next piece
            new_next = PieceType(self._rng.randint(0, 6))

            new_state = GameState(
                board=new_board,
                active_piece=next_piece_type,
                active_position=spawn_pos,
                active_rotation=0,
                next_piece=new_next,
                score=score,
                level=level,
                lines_cleared=lines_cleared,
                is_game_over=False,
            )
        else:
            # No piece locked this step — no line clear
            self.last_cleared_rows = []
            new_state = GameState(
                board=new_board,
                active_piece=piece,
                active_position=new_pos,
                active_rotation=new_rotation,
                next_piece=state.next_piece,
                score=score,
                level=level,
                lines_cleared=lines_cleared,
                is_game_over=False,
            )

        # Placeholder frame (rendering is task 2.4)
        frame = np.zeros((256, 256, 3), dtype=np.uint8)

        return new_state, frame, new_state.is_game_over

    def get_line_clear_animation_frames(
        self, state: GameState, cleared_rows: List[int]
    ) -> List[np.ndarray]:
        """Generate 3 animation frames for line clearing.

        Produces a flash/fade visual effect on the cleared rows:
        - Frame 1: Cleared rows flash white (all cells become white)
        - Frame 2: Cleared rows fade to 50% brightness (cells at half intensity)
        - Frame 3: Cleared rows fade to black (cells become empty/black)

        The animation is deterministic: same board state + same cleared rows
        always produces identical animation frames.

        Args:
            state: The game state with the piece already placed (before row removal).
                   The board should contain the filled rows that triggered the clear.
            cleared_rows: List of row indices that are being cleared.

        Returns:
            List of exactly 3 rendered frames (256×256×3 uint8 numpy arrays)
            showing the clearing animation.
        """
        if not cleared_rows:
            return []

        # Lazy import to avoid circular dependency (renderer imports PIECE_SHAPES from here)
        from src.data_engine.renderer import (
            render,
            FRAME_SIZE,
            GRID_LEFT,
            GRID_TOP,
            CELL_WIDTH,
            CELL_HEIGHT,
            GRID_RIGHT,
        )

        frames: List[np.ndarray] = []

        # Render the base frame (board with piece placed, before clearing)
        base_frame = render(state)

        # Frame 1: Flash white — cleared rows become white
        frame1 = base_frame.copy()
        for row in cleared_rows:
            y_start = GRID_TOP + row * CELL_HEIGHT
            y_end = y_start + CELL_HEIGHT
            # Clamp to frame bounds
            y_start = max(y_start, 0)
            y_end = min(y_end, FRAME_SIZE)
            x_start = GRID_LEFT
            x_end = GRID_RIGHT
            frame1[y_start:y_end, x_start:x_end] = (255, 255, 255)
        frames.append(frame1)

        # Frame 2: Fade to 50% — cleared rows at half brightness
        frame2 = base_frame.copy()
        for row in cleared_rows:
            y_start = GRID_TOP + row * CELL_HEIGHT
            y_end = y_start + CELL_HEIGHT
            y_start = max(y_start, 0)
            y_end = min(y_end, FRAME_SIZE)
            x_start = GRID_LEFT
            x_end = GRID_RIGHT
            frame2[y_start:y_end, x_start:x_end] = (128, 128, 128)
        frames.append(frame2)

        # Frame 3: Fade to black — cleared rows become empty
        frame3 = base_frame.copy()
        for row in cleared_rows:
            y_start = GRID_TOP + row * CELL_HEIGHT
            y_end = y_start + CELL_HEIGHT
            y_start = max(y_start, 0)
            y_end = min(y_end, FRAME_SIZE)
            x_start = GRID_LEFT
            x_end = GRID_RIGHT
            frame3[y_start:y_end, x_start:x_end] = (0, 0, 0)
        frames.append(frame3)

        return frames

    # --- Private helper methods ---

    def _get_spawn_position(self, piece: PieceType) -> Tuple[int, int]:
        """Get the spawn position for a piece (top-center of board).

        Pieces spawn at row 0, centered horizontally.
        """
        if piece == PieceType.I:
            return (0, 3)  # I piece is 4 wide, starts at col 3
        elif piece == PieceType.O:
            return (0, 4)  # O piece is 2 wide, starts at col 4
        else:
            return (0, 3)  # 3-wide pieces start at col 3

    def _get_piece_cells(
        self, piece: PieceType, position: Tuple[int, int], rotation: int
    ) -> List[Tuple[int, int]]:
        """Get absolute board positions for all cells of a piece."""
        offsets = PIECE_SHAPES[piece][rotation]
        row, col = position
        return [(row + dr, col + dc) for dr, dc in offsets]

    def _collides(
        self,
        board: np.ndarray,
        piece: PieceType,
        position: Tuple[int, int],
        rotation: int,
    ) -> bool:
        """Check if a piece placement collides with walls or placed pieces."""
        cells = self._get_piece_cells(piece, position, rotation)
        for r, c in cells:
            # Check bounds
            if r < 0 or r >= self._board_height:
                return True
            if c < 0 or c >= self._board_width:
                return True
            # Check collision with placed pieces
            if board[r, c] != 0:
                return True
        return False

    def _try_wall_kicks(
        self,
        board: np.ndarray,
        piece: PieceType,
        position: Tuple[int, int],
        from_rotation: int,
        to_rotation: int,
    ) -> Optional[Tuple[Tuple[int, int], int]]:
        """Try SRS wall kicks for a rotation. Returns (new_pos, new_rotation) or None."""
        kick_table = (
            WALL_KICKS_I if piece == PieceType.I else WALL_KICKS_JLSTZ
        )

        key = (from_rotation, to_rotation)
        if key not in kick_table:
            return None

        kicks = kick_table[key]
        for dr, dc in kicks:
            candidate_pos = (position[0] + dr, position[1] + dc)
            if not self._collides(board, piece, candidate_pos, to_rotation):
                return (candidate_pos, to_rotation)

        return None

    def _hard_drop_position(
        self,
        board: np.ndarray,
        piece: PieceType,
        position: Tuple[int, int],
        rotation: int,
    ) -> Tuple[int, int]:
        """Find the lowest valid position for a piece (hard drop target)."""
        row, col = position
        while not self._collides(board, piece, (row + 1, col), rotation):
            row += 1
        return (row, col)

    def _place_piece(
        self,
        board: np.ndarray,
        piece: PieceType,
        position: Tuple[int, int],
        rotation: int,
    ) -> np.ndarray:
        """Place a piece on the board. Returns new board with piece cells filled."""
        new_board = board.copy()
        cells = self._get_piece_cells(piece, position, rotation)
        # Cell value is piece type + 1 (so 1-7, leaving 0 for empty)
        value = int(piece) + 1
        for r, c in cells:
            if 0 <= r < self._board_height and 0 <= c < self._board_width:
                new_board[r, c] = value
        return new_board

    def _find_full_rows(self, board: np.ndarray) -> List[int]:
        """Find all completely filled rows."""
        full_rows = []
        for row in range(self._board_height):
            if np.all(board[row] != 0):
                full_rows.append(row)
        return full_rows

    def _clear_rows(self, board: np.ndarray, rows: List[int]) -> np.ndarray:
        """Remove full rows and shift everything above them down."""
        new_board = board.copy()
        # Sort rows in descending order to process from bottom up
        rows_sorted = sorted(rows, reverse=True)

        for row in rows_sorted:
            # Shift all rows above this one down by 1
            new_board[1 : row + 1] = new_board[0:row]
            # Clear the top row
            new_board[0] = 0

        return new_board

    def _calculate_line_score(self, num_lines: int, level: int) -> int:
        """Calculate score for clearing lines (Nintendo scoring)."""
        scores = {1: 100, 2: 300, 3: 500, 4: 800}
        base = scores.get(num_lines, 0)
        return base * level

    def _calculate_level(self, total_lines_cleared: int) -> int:
        """Calculate level based on total lines cleared."""
        return (total_lines_cleared // 10) + 1

    def _get_gravity_interval(self, level: int) -> int:
        """Get number of steps between gravity drops based on level.

        At 10 steps per second:
        - Level 1: drops every 10 steps (1 per second)
        - Level 2: drops every 8 steps
        - Higher levels: faster
        """
        # Gravity speeds up with level
        intervals = {
            1: 10,
            2: 8,
            3: 7,
            4: 6,
            5: 5,
            6: 4,
            7: 3,
            8: 3,
            9: 2,
            10: 2,
        }
        if level >= 10:
            return 1
        return intervals.get(level, max(1, 11 - level))
