"""Keyboard input capture and action mapping for the display window.

Maps pygame key events to game actions using a last-key-down-wins policy:
only the most recent key-down event within a frame interval is used.

Key mappings:
- K_LEFT → MOVE_LEFT
- K_RIGHT → MOVE_RIGHT
- K_UP → ROTATE_CW
- K_z → ROTATE_CCW
- K_SPACE → HARD_DROP
- K_F3 → toggle debug overlay
- K_ESCAPE → quit
- K_RETURN → restart (at game-over prompt)
"""

from typing import List

import pygame

from src.data_models import Action

# Key-to-action mapping for gameplay inputs
_KEY_ACTION_MAP = {
    pygame.K_LEFT: Action.MOVE_LEFT,
    pygame.K_RIGHT: Action.MOVE_RIGHT,
    pygame.K_UP: Action.ROTATE_CW,
    pygame.K_z: Action.ROTATE_CCW,
    pygame.K_SPACE: Action.HARD_DROP,
}


class InputHandler:
    """Handles keyboard input capture and action mapping.

    Processes pygame events and maps key-down events to game actions.
    Uses last-key-down-wins policy: if multiple mapped keys are pressed
    within a single frame interval, the last one determines the action.

    Also tracks meta-state: debug toggle (F3), quit request (Escape),
    and restart request (Enter at game-over).
    """

    def __init__(self) -> None:
        """Initialize input handler with clean state."""
        self._quit_requested = False
        self._restart_requested = False
        self._debug_toggled = False
        self._debug_enabled = False

    def poll_action(self, events: List[pygame.event.Event]) -> Action:
        """Process events and return the action for this frame.

        Scans all KEYDOWN events in the list. The last mapped gameplay key
        determines the returned action. Also handles F3, Escape, and Enter.

        Args:
            events: List of pygame events from this frame.

        Returns:
            The action corresponding to the last mapped key-down event,
            or Action.NO_OP if no gameplay key was pressed.
        """
        self._restart_requested = False
        self._debug_toggled = False

        last_action = Action.NO_OP

        for event in events:
            if event.type != pygame.KEYDOWN:
                continue

            key = event.key

            if key == pygame.K_ESCAPE:
                self._quit_requested = True
            elif key == pygame.K_RETURN:
                self._restart_requested = True
            elif key == pygame.K_F3:
                self._debug_enabled = not self._debug_enabled
                self._debug_toggled = True
            elif key in _KEY_ACTION_MAP:
                last_action = _KEY_ACTION_MAP[key]

        return last_action

    @property
    def is_quit_requested(self) -> bool:
        """Whether Escape was pressed (session save and quit)."""
        return self._quit_requested

    @property
    def is_restart_requested(self) -> bool:
        """Whether Enter was pressed (restart at game-over prompt)."""
        return self._restart_requested

    @property
    def is_debug_toggled(self) -> bool:
        """Whether F3 was pressed this frame (debug overlay toggle)."""
        return self._debug_toggled

    @property
    def debug_enabled(self) -> bool:
        """Whether the debug overlay is currently active."""
        return self._debug_enabled
