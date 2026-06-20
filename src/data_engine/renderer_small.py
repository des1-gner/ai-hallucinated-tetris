"""Minimal 64×64 renderer for fast training.

Renders just the Tetris board (10×20 grid) as colored cells.
No text, no panels — pure game state visualization.
Each cell is 3×3 pixels, giving a 30×60 play area centered in 64×64.
"""

from typing import Dict, Tuple

import numpy as np

from src.data_models import GameState, PieceType
from src.data_engine.tetris_sim import PIECE_SHAPES

FRAME_SIZE = 64
CELL_W = 3
CELL_H = 3
GRID_W = 10 * CELL_W  # 30
GRID_H = 20 * CELL_H  # 60
# Center the grid in 64×64
GRID_LEFT = (FRAME_SIZE - GRID_W) // 2  # 17
GRID_TOP = (FRAME_SIZE - GRID_H) // 2   # 2

# Piece colors (RGB) indexed by cell value 1-7
PIECE_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (0, 240, 240),    # I - cyan
    2: (240, 240, 0),    # O - yellow
    3: (160, 0, 240),    # T - purple
    4: (0, 240, 0),      # S - green
    5: (240, 0, 0),      # Z - red
    6: (0, 0, 240),      # J - blue
    7: (240, 160, 0),    # L - orange
}

BG_COLOR = (0, 0, 0)
GRID_LINE_COLOR = (30, 30, 30)


def render_small(state: GameState) -> np.ndarray:
    """Render game state to a 64×64 RGB frame.

    Deterministic: same state always produces identical output.

    Args:
        state: Current game state.

    Returns:
        64×64×3 uint8 numpy array.
    """
    frame = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)

    # Draw board cells
    for row in range(20):
        for col in range(10):
            val = int(state.board[row, col])
            if val != 0:
                _draw_cell(frame, row, col, PIECE_COLORS[val])

    # Draw active piece
    offsets = PIECE_SHAPES[state.active_piece][state.active_rotation]
    color = PIECE_COLORS[int(state.active_piece) + 1]
    pr, pc = state.active_position
    for dr, dc in offsets:
        r, c = pr + dr, pc + dc
        if 0 <= r < 20 and 0 <= c < 10:
            _draw_cell(frame, r, c, color)

    # Draw faint grid lines (every cell boundary)
    for col in range(1, 10):
        x = GRID_LEFT + col * CELL_W
        frame[GRID_TOP:GRID_TOP + GRID_H, x] = GRID_LINE_COLOR
    for row in range(1, 20):
        y = GRID_TOP + row * CELL_H
        frame[y, GRID_LEFT:GRID_LEFT + GRID_W] = GRID_LINE_COLOR

    return frame


def _draw_cell(frame: np.ndarray, row: int, col: int, color: Tuple[int, int, int]) -> None:
    """Fill a single grid cell with color."""
    x = GRID_LEFT + col * CELL_W
    y = GRID_TOP + row * CELL_H
    # Fill entire cell (3×3)
    frame[y:y + CELL_H, x:x + CELL_W] = color
