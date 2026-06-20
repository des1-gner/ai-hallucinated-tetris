"""Unit tests for InputHandler and OverlayRenderer."""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Mock pygame before importing modules that depend on it
mock_pygame = MagicMock()
mock_pygame.KEYDOWN = 768
mock_pygame.K_LEFT = 1073741904
mock_pygame.K_RIGHT = 1073741903
mock_pygame.K_UP = 1073741906
mock_pygame.K_z = 122
mock_pygame.K_SPACE = 32
mock_pygame.K_F3 = 1073741884
mock_pygame.K_ESCAPE = 27
mock_pygame.K_RETURN = 13
mock_pygame.QUIT = 256


def _make_keydown_event(key: int) -> MagicMock:
    """Create a mock KEYDOWN event with the given key."""
    event = MagicMock()
    event.type = mock_pygame.KEYDOWN
    event.key = key
    return event


def _import_input_handler():
    """Import InputHandler with pygame mocked."""
    with patch.dict(sys.modules, {"pygame": mock_pygame}):
        sys.modules.pop("src.display.input_handler", None)
        sys.modules.pop("src.display", None)
        from src.display.input_handler import InputHandler
        return InputHandler


class TestKeyToActionMapping:
    """Tests for key-to-action mapping correctness."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_left_maps_to_move_left(self):
        """K_LEFT maps to MOVE_LEFT action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_LEFT)]
        action = handler.poll_action(events)
        assert action == Action.MOVE_LEFT

    def test_right_maps_to_move_right(self):
        """K_RIGHT maps to MOVE_RIGHT action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_RIGHT)]
        action = handler.poll_action(events)
        assert action == Action.MOVE_RIGHT

    def test_up_maps_to_rotate_cw(self):
        """K_UP maps to ROTATE_CW action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_UP)]
        action = handler.poll_action(events)
        assert action == Action.ROTATE_CW

    def test_z_maps_to_rotate_ccw(self):
        """K_z maps to ROTATE_CCW action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_z)]
        action = handler.poll_action(events)
        assert action == Action.ROTATE_CCW

    def test_space_maps_to_hard_drop(self):
        """K_SPACE maps to HARD_DROP action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_SPACE)]
        action = handler.poll_action(events)
        assert action == Action.HARD_DROP


class TestLastKeyDownWins:
    """Tests for last-key-down-wins policy."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_last_key_wins_when_multiple_pressed(self):
        """When multiple gameplay keys pressed, last one wins."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [
            _make_keydown_event(mock_pygame.K_LEFT),
            _make_keydown_event(mock_pygame.K_RIGHT),
            _make_keydown_event(mock_pygame.K_SPACE),
        ]
        action = handler.poll_action(events)
        assert action == Action.HARD_DROP

    def test_last_of_two_keys(self):
        """With two keys, the second determines the action."""
        from src.data_models import Action

        handler = self.InputHandler()
        events = [
            _make_keydown_event(mock_pygame.K_UP),
            _make_keydown_event(mock_pygame.K_LEFT),
        ]
        action = handler.poll_action(events)
        assert action == Action.MOVE_LEFT


class TestNoMappedKeyReturnsNoOp:
    """Tests that unmapped keys or empty events return NO_OP."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_empty_events_returns_no_op(self):
        """No events returns NO_OP."""
        from src.data_models import Action

        handler = self.InputHandler()
        action = handler.poll_action([])
        assert action == Action.NO_OP

    def test_non_keydown_event_returns_no_op(self):
        """Non-KEYDOWN events are ignored."""
        from src.data_models import Action

        handler = self.InputHandler()
        event = MagicMock()
        event.type = 999  # Not KEYDOWN
        action = handler.poll_action([event])
        assert action == Action.NO_OP

    def test_unmapped_key_returns_no_op(self):
        """A key that isn't in the mapping returns NO_OP."""
        from src.data_models import Action

        handler = self.InputHandler()
        event = _make_keydown_event(9999)  # Unmapped key
        action = handler.poll_action([event])
        assert action == Action.NO_OP


class TestF3TogglesDebug:
    """Tests for F3 debug overlay toggle."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_f3_toggles_debug_on(self):
        """F3 toggles debug_enabled from False to True."""
        handler = self.InputHandler()
        assert handler.debug_enabled is False

        events = [_make_keydown_event(mock_pygame.K_F3)]
        handler.poll_action(events)

        assert handler.debug_enabled is True
        assert handler.is_debug_toggled is True

    def test_f3_toggles_debug_off(self):
        """Second F3 press toggles debug_enabled back to False."""
        handler = self.InputHandler()

        # Toggle on
        handler.poll_action([_make_keydown_event(mock_pygame.K_F3)])
        assert handler.debug_enabled is True

        # Toggle off
        handler.poll_action([_make_keydown_event(mock_pygame.K_F3)])
        assert handler.debug_enabled is False

    def test_debug_toggled_resets_each_frame(self):
        """is_debug_toggled is only true for the frame where F3 was pressed."""
        handler = self.InputHandler()

        handler.poll_action([_make_keydown_event(mock_pygame.K_F3)])
        assert handler.is_debug_toggled is True

        # Next frame without F3
        handler.poll_action([])
        assert handler.is_debug_toggled is False


class TestEscapeSetsQuit:
    """Tests for Escape key setting quit flag."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_escape_sets_quit_requested(self):
        """Pressing Escape sets is_quit_requested to True."""
        handler = self.InputHandler()
        assert handler.is_quit_requested is False

        events = [_make_keydown_event(mock_pygame.K_ESCAPE)]
        handler.poll_action(events)

        assert handler.is_quit_requested is True

    def test_quit_stays_true_after_set(self):
        """Once quit is requested, it stays requested (latched)."""
        handler = self.InputHandler()

        handler.poll_action([_make_keydown_event(mock_pygame.K_ESCAPE)])
        assert handler.is_quit_requested is True

        # Next frame without escape
        handler.poll_action([])
        assert handler.is_quit_requested is True


class TestEnterRestart:
    """Tests for Enter key restart at game-over."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.InputHandler = _import_input_handler()

    def test_enter_sets_restart_requested(self):
        """Pressing Enter sets is_restart_requested to True."""
        handler = self.InputHandler()
        events = [_make_keydown_event(mock_pygame.K_RETURN)]
        handler.poll_action(events)
        assert handler.is_restart_requested is True

    def test_restart_resets_each_frame(self):
        """is_restart_requested only lasts one frame."""
        handler = self.InputHandler()

        handler.poll_action([_make_keydown_event(mock_pygame.K_RETURN)])
        assert handler.is_restart_requested is True

        handler.poll_action([])
        assert handler.is_restart_requested is False


def _import_overlay_renderer():
    """Import OverlayRenderer with pygame mocked (needed for __init__.py chain)."""
    with patch.dict(sys.modules, {"pygame": mock_pygame}):
        sys.modules.pop("src.display.overlays", None)
        sys.modules.pop("src.display.input_handler", None)
        sys.modules.pop("src.display", None)
        from src.display.overlays import OverlayRenderer
        return OverlayRenderer


class TestGameOverOverlay:
    """Tests for game-over prompt overlay."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.OverlayRenderer = _import_overlay_renderer()

    def test_game_over_overlay_modifies_frame(self):
        """render_game_over_prompt produces a different frame from input."""
        renderer = self.OverlayRenderer()
        frame = np.full((256, 256, 3), 100, dtype=np.uint8)
        result = renderer.render_game_over_prompt(frame)

        # Result should differ from the input
        assert not np.array_equal(result, frame)

    def test_game_over_overlay_preserves_shape(self):
        """render_game_over_prompt output has same shape as input."""
        renderer = self.OverlayRenderer()
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        result = renderer.render_game_over_prompt(frame)

        assert result.shape == (256, 256, 3)
        assert result.dtype == np.uint8

    def test_game_over_overlay_does_not_modify_original(self):
        """render_game_over_prompt returns a new array, not modifying input."""
        renderer = self.OverlayRenderer()
        frame = np.full((256, 256, 3), 128, dtype=np.uint8)
        original = frame.copy()
        renderer.render_game_over_prompt(frame)

        assert np.array_equal(frame, original)

    def test_game_over_overlay_darkens_frame(self):
        """Game over overlay darkens the base frame pixels."""
        renderer = self.OverlayRenderer()
        frame = np.full((256, 256, 3), 200, dtype=np.uint8)
        result = renderer.render_game_over_prompt(frame)

        # Outside the text box, pixels should be darkened (200 // 2 = 100)
        # Check a corner pixel that's outside the overlay box
        assert result[0, 0, 0] == 100


class TestDebugOverlay:
    """Tests for debug overlay FPS/latency text."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.OverlayRenderer = _import_overlay_renderer()

    def test_debug_overlay_adds_text_to_frame(self):
        """render_debug_overlay modifies the frame with text."""
        renderer = self.OverlayRenderer()
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        result = renderer.render_debug_overlay(frame, fps=5.0, latency_ms=150.0)

        # The result should have non-zero pixels (green text)
        assert np.any(result > 0)

    def test_debug_overlay_preserves_shape(self):
        """render_debug_overlay output has same shape as input."""
        renderer = self.OverlayRenderer()
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        result = renderer.render_debug_overlay(frame, fps=5.0, latency_ms=100.0)

        assert result.shape == (256, 256, 3)
        assert result.dtype == np.uint8

    def test_debug_overlay_contains_green_pixels(self):
        """Debug overlay renders green text (the debug color)."""
        renderer = self.OverlayRenderer()
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        result = renderer.render_debug_overlay(frame, fps=5.0, latency_ms=100.0)

        # Check that green channel has values > 0 (debug text is green)
        green_pixels = result[:, :, 1]
        assert np.any(green_pixels == 255)

    def test_debug_overlay_does_not_modify_original(self):
        """render_debug_overlay returns a new array."""
        renderer = self.OverlayRenderer()
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        original = frame.copy()
        renderer.render_debug_overlay(frame, fps=5.0, latency_ms=100.0)

        assert np.array_equal(frame, original)
