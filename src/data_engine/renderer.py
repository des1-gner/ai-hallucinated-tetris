"""Deterministic frame renderer for Tetris game state.

Renders a GameState to a 256×256 RGB uint8 numpy array.
Guarantees pixel-identical output for identical inputs — no anti-aliasing,
no random elements, no system fonts.

Layout:
- Play area (10×20 grid) on left: columns 4-163 (160px), rows 28-227 (200px)
- Right panel: next piece preview, score, level
- Grid lines visible (dark gray on black)

Piece colors (cell values 1-7 map to PieceType enum + 1):
  1 (I): cyan, 2 (O): yellow, 3 (T): purple,
  4 (S): green, 5 (Z): red, 6 (J): blue, 7 (L): orange
"""

from typing import Dict, List, Tuple

import numpy as np

from src.data_models import GameState, PieceType
from src.data_engine.tetris_sim import PIECE_SHAPES

# --- Constants ---

FRAME_SIZE = 256

# Play area layout
GRID_LEFT = 4
GRID_TOP = 28
CELL_SIZE = 10  # pixels per cell (10 cols * 10 = 100... we use 16px for wider look)
# Actually: 160px wide / 10 cols = 16px per col, 200px tall / 20 rows = 10px per row
CELL_WIDTH = 16  # pixels per column
CELL_HEIGHT = 10  # pixels per row
GRID_WIDTH = CELL_WIDTH * 10  # 160 px
GRID_HEIGHT = CELL_HEIGHT * 20  # 200 px
GRID_RIGHT = GRID_LEFT + GRID_WIDTH  # 164
GRID_BOTTOM = GRID_TOP + GRID_HEIGHT  # 228

# Right panel
PANEL_LEFT = GRID_RIGHT + 8  # 172
PANEL_TOP = GRID_TOP

# Colors (RGB)
COLOR_BG = (0, 0, 0)
COLOR_GRID_LINE = (40, 40, 40)
COLOR_BORDER = (80, 80, 80)
COLOR_TEXT = (200, 200, 200)
COLOR_LABEL = (150, 150, 150)

# Piece colors indexed by cell value (1-7)
PIECE_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (0, 240, 240),    # I - cyan
    2: (240, 240, 0),    # O - yellow
    3: (160, 0, 240),    # T - purple
    4: (0, 240, 0),      # S - green
    5: (240, 0, 0),      # Z - red
    6: (0, 0, 240),      # J - blue
    7: (240, 160, 0),    # L - orange
}

# --- Pixel Font (5×7 bitmaps for digits 0-9) ---
# Each digit is a 7-row × 5-col bitmap (1 = pixel on, 0 = off)

DIGIT_BITMAPS: Dict[str, List[List[int]]] = {
    "0": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1],
        [1, 1, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "1": [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
    ],
    "2": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 1, 1, 0],
        [0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ],
    "3": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "4": [
        [0, 0, 0, 1, 0],
        [0, 0, 1, 1, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1, 0],
    ],
    "5": [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "6": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "7": [
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ],
    "8": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "9": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
}

# Letter bitmaps for labels (5×7)
LETTER_BITMAPS: Dict[str, List[List[int]]] = {
    "S": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [0, 1, 1, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "C": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "O": [
        [0, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 1, 1, 0],
    ],
    "R": [
        [1, 1, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 0],
        [1, 0, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ],
    "E": [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ],
    "L": [
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
    ],
    "V": [
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    "N": [
        [1, 0, 0, 0, 1],
        [1, 1, 0, 0, 1],
        [1, 0, 1, 0, 1],
        [1, 0, 0, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
    ],
    "X": [
        [1, 0, 0, 0, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [1, 0, 0, 0, 1],
    ],
    "T": [
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ],
}

# Combine digits and letters into one lookup
CHAR_BITMAPS: Dict[str, List[List[int]]] = {**DIGIT_BITMAPS, **LETTER_BITMAPS}

# Font rendering constants
CHAR_WIDTH = 5
CHAR_HEIGHT = 7
CHAR_SPACING = 1  # pixels between characters


def render(state: GameState) -> np.ndarray:
    """Render a game state to a 256×256 RGB numpy array.

    Deterministic: identical GameState always produces pixel-identical output.
    No anti-aliasing, no random elements, integer coordinates only.

    Args:
        state: The current game state to render.

    Returns:
        256×256×3 uint8 numpy array (RGB).
    """
    frame = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)

    # 1. Draw grid border
    _draw_border(frame)

    # 2. Draw grid lines
    _draw_grid_lines(frame)

    # 3. Draw placed pieces (board)
    _draw_board(frame, state.board)

    # 4. Draw active piece
    _draw_active_piece(frame, state)

    # 5. Draw next-piece preview
    _draw_next_piece(frame, state.next_piece)

    # 6. Draw score
    _draw_label(frame, "SCORE", PANEL_LEFT, PANEL_TOP)
    _draw_number(frame, state.score, PANEL_LEFT, PANEL_TOP + 10)

    # 7. Draw level
    _draw_label(frame, "LEVEL", PANEL_LEFT, PANEL_TOP + 30)
    _draw_number(frame, state.level, PANEL_LEFT, PANEL_TOP + 40)

    # 8. Draw "NEXT" label above preview
    _draw_label(frame, "NEXT", PANEL_LEFT, PANEL_TOP + 60)

    return frame


def _draw_border(frame: np.ndarray) -> None:
    """Draw a 1px border around the play area."""
    # Top border
    frame[GRID_TOP - 1, GRID_LEFT - 1:GRID_RIGHT + 1] = COLOR_BORDER
    # Bottom border
    frame[GRID_BOTTOM, GRID_LEFT - 1:GRID_RIGHT + 1] = COLOR_BORDER
    # Left border
    frame[GRID_TOP - 1:GRID_BOTTOM + 1, GRID_LEFT - 1] = COLOR_BORDER
    # Right border
    frame[GRID_TOP - 1:GRID_BOTTOM + 1, GRID_RIGHT] = COLOR_BORDER


def _draw_grid_lines(frame: np.ndarray) -> None:
    """Draw internal grid lines (dark gray)."""
    # Vertical lines
    for col in range(1, 10):
        x = GRID_LEFT + col * CELL_WIDTH
        frame[GRID_TOP:GRID_BOTTOM, x] = COLOR_GRID_LINE

    # Horizontal lines
    for row in range(1, 20):
        y = GRID_TOP + row * CELL_HEIGHT
        frame[y, GRID_LEFT:GRID_RIGHT] = COLOR_GRID_LINE


def _draw_board(frame: np.ndarray, board: np.ndarray) -> None:
    """Draw all placed pieces on the board."""
    for row in range(board.shape[0]):
        for col in range(board.shape[1]):
            cell_val = int(board[row, col])
            if cell_val != 0:
                _draw_cell(frame, row, col, PIECE_COLORS[cell_val])


def _draw_active_piece(frame: np.ndarray, state: GameState) -> None:
    """Draw the currently active (falling) piece."""
    piece = state.active_piece
    rotation = state.active_rotation
    pos_row, pos_col = state.active_position

    offsets = PIECE_SHAPES[piece][rotation]
    color = PIECE_COLORS[int(piece) + 1]

    for dr, dc in offsets:
        r = pos_row + dr
        c = pos_col + dc
        # Only draw if within visible board
        if 0 <= r < 20 and 0 <= c < 10:
            _draw_cell(frame, r, c, color)


def _draw_cell(frame: np.ndarray, row: int, col: int, color: Tuple[int, int, int]) -> None:
    """Draw a single cell at grid position (row, col) with given color.

    Leaves a 1px dark border within the cell for visual separation.
    """
    x = GRID_LEFT + col * CELL_WIDTH
    y = GRID_TOP + row * CELL_HEIGHT

    # Fill cell interior (with 1px padding for visual separation)
    x1 = x + 1
    y1 = y + 1
    x2 = x + CELL_WIDTH - 1
    y2 = y + CELL_HEIGHT - 1

    # Clamp to frame bounds
    x1 = max(x1, 0)
    y1 = max(y1, 0)
    x2 = min(x2, FRAME_SIZE)
    y2 = min(y2, FRAME_SIZE)

    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = color


def _draw_next_piece(frame: np.ndarray, piece: PieceType) -> None:
    """Draw the next piece preview in the right panel."""
    # Preview area starts below NEXT label
    preview_x = PANEL_LEFT
    preview_y = PANEL_TOP + 72

    # Draw a small box for the preview
    box_w = 4 * 8 + 4  # 4 cells * 8px each + border
    box_h = 4 * 8 + 4
    # Border of preview box
    _draw_rect_border(frame, preview_x, preview_y, box_w, box_h, COLOR_BORDER)

    # Draw the piece in rotation 0, centered in the box
    offsets = PIECE_SHAPES[piece][0]
    color = PIECE_COLORS[int(piece) + 1]

    # Find bounding box of piece to center it
    min_r = min(dr for dr, dc in offsets)
    max_r = max(dr for dr, dc in offsets)
    min_c = min(dc for dr, dc in offsets)
    max_c = max(dc for dr, dc in offsets)

    piece_h = max_r - min_r + 1
    piece_w = max_c - min_c + 1

    # Center offset within the preview box (interior is box_w-2 x box_h-2)
    interior_w = box_w - 4
    interior_h = box_h - 4
    offset_x = (interior_w - piece_w * 8) // 2
    offset_y = (interior_h - piece_h * 8) // 2

    for dr, dc in offsets:
        cell_r = dr - min_r
        cell_c = dc - min_c
        px = preview_x + 2 + offset_x + cell_c * 8
        py = preview_y + 2 + offset_y + cell_r * 8
        # Draw 8x8 cell with 1px padding
        _fill_rect(frame, px + 1, py + 1, 6, 6, color)


def _draw_rect_border(
    frame: np.ndarray, x: int, y: int, w: int, h: int, color: Tuple[int, int, int]
) -> None:
    """Draw a 1px rectangle border."""
    # Top
    _fill_rect(frame, x, y, w, 1, color)
    # Bottom
    _fill_rect(frame, x, y + h - 1, w, 1, color)
    # Left
    _fill_rect(frame, x, y, 1, h, color)
    # Right
    _fill_rect(frame, x + w - 1, y, 1, h, color)


def _fill_rect(
    frame: np.ndarray, x: int, y: int, w: int, h: int, color: Tuple[int, int, int]
) -> None:
    """Fill a rectangle in the frame. Coordinates are (x=col, y=row)."""
    # Clamp to frame bounds
    x1 = max(x, 0)
    y1 = max(y, 0)
    x2 = min(x + w, FRAME_SIZE)
    y2 = min(y + h, FRAME_SIZE)

    if x2 > x1 and y2 > y1:
        frame[y1:y2, x1:x2] = color


def _draw_label(frame: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw a text label using pixel font."""
    _draw_text(frame, text, x, y, COLOR_LABEL)


def _draw_number(frame: np.ndarray, value: int, x: int, y: int) -> None:
    """Draw a number using pixel font."""
    text = str(value)
    _draw_text(frame, text, x, y, COLOR_TEXT)


def _draw_text(
    frame: np.ndarray, text: str, x: int, y: int, color: Tuple[int, int, int]
) -> None:
    """Draw text string using built-in pixel font bitmaps."""
    cursor_x = x
    for ch in text:
        bitmap = CHAR_BITMAPS.get(ch)
        if bitmap is not None:
            _draw_char(frame, bitmap, cursor_x, y, color)
        cursor_x += CHAR_WIDTH + CHAR_SPACING


def _draw_char(
    frame: np.ndarray,
    bitmap: List[List[int]],
    x: int,
    y: int,
    color: Tuple[int, int, int],
) -> None:
    """Draw a single character bitmap at position (x, y)."""
    for row_idx, row_data in enumerate(bitmap):
        for col_idx, pixel in enumerate(row_data):
            if pixel:
                px = x + col_idx
                py = y + row_idx
                if 0 <= px < FRAME_SIZE and 0 <= py < FRAME_SIZE:
                    frame[py, px] = color
