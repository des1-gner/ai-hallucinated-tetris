"""Unit tests for DisplayWindow class."""

import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.data_models import DisplayConfig

# Mock pygame before importing DisplayWindow since pygame may not be installed
mock_pygame = MagicMock()
mock_pygame.QUIT = 256


class TestDisplayConfig:
    """Tests for DisplayConfig defaults."""

    def test_default_scale_factor(self):
        config = DisplayConfig()
        assert config.scale_factor == 2

    def test_default_window_title(self):
        config = DisplayConfig()
        assert config.window_title == "AI Tetris"

    def test_default_target_fps(self):
        config = DisplayConfig()
        assert config.target_fps == 5.0

    def test_custom_config(self):
        config = DisplayConfig(scale_factor=3, window_title="Test", target_fps=10.0)
        assert config.scale_factor == 3
        assert config.window_title == "Test"
        assert config.target_fps == 10.0


def _import_display_window():
    """Import DisplayWindow with pygame mocked."""
    with patch.dict(sys.modules, {"pygame": mock_pygame}):
        # Remove cached module to force reimport with mock
        sys.modules.pop("src.display.window", None)
        sys.modules.pop("src.display", None)
        from src.display.window import DisplayWindow
        return DisplayWindow


class TestDisplayWindowInit:
    """Tests for DisplayWindow initialization with mocked pygame."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.DisplayWindow = _import_display_window()

    def test_init_default_config(self):
        """Window initializes at 512x512 with default 2x scale."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)

        mock_pygame.init.assert_called_once()
        mock_pygame.display.set_mode.assert_called_once_with((512, 512))
        mock_pygame.display.set_caption.assert_called_once_with("AI Tetris")
        assert window.is_open is True
        assert window.scale_factor == 2
        assert window.window_size == 512

    def test_init_1x_scale(self):
        """Window initializes at 256x256 with 1x scale."""
        config = DisplayConfig(scale_factor=1)
        window = self.DisplayWindow(config)

        mock_pygame.display.set_mode.assert_called_once_with((256, 256))
        assert window.scale_factor == 1
        assert window.window_size == 256

    def test_init_4x_scale(self):
        """Window initializes at 1024x1024 with 4x scale."""
        config = DisplayConfig(scale_factor=4)
        window = self.DisplayWindow(config)

        mock_pygame.display.set_mode.assert_called_once_with((1024, 1024))
        assert window.scale_factor == 4
        assert window.window_size == 1024

    def test_init_clamps_scale_factor_high(self):
        """Scale factor is clamped to max 4."""
        config = DisplayConfig(scale_factor=8)
        window = self.DisplayWindow(config)

        assert window.scale_factor == 4
        assert window.window_size == 1024

    def test_init_clamps_scale_factor_low(self):
        """Scale factor is clamped to min 1."""
        config = DisplayConfig(scale_factor=0)
        window = self.DisplayWindow(config)

        assert window.scale_factor == 1
        assert window.window_size == 256


class TestShowFrame:
    """Tests for show_frame method with mocked pygame."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.DisplayWindow = _import_display_window()

    def test_show_frame_accepts_valid_array(self):
        """show_frame accepts a (256, 256, 3) uint8 array."""
        mock_surface = MagicMock()
        mock_pygame.surfarray.make_surface.return_value = mock_surface
        mock_scaled = MagicMock()
        mock_pygame.transform.scale.return_value = mock_scaled

        config = DisplayConfig()
        window = self.DisplayWindow(config)

        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        window.show_frame(frame)

        mock_pygame.surfarray.make_surface.assert_called_once()
        mock_pygame.transform.scale.assert_called_once_with(
            mock_surface, (512, 512)
        )

    def test_show_frame_rejects_wrong_shape(self):
        """show_frame raises ValueError for wrong array shape."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)

        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="Expected frame shape"):
            window.show_frame(frame)

    def test_show_frame_rejects_wrong_dtype(self):
        """show_frame raises ValueError for non-uint8 dtype."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)

        frame = np.zeros((256, 256, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="Expected frame dtype uint8"):
            window.show_frame(frame)

    def test_show_frame_no_scale_at_1x(self):
        """show_frame does not scale when factor is 1x."""
        mock_surface = MagicMock()
        mock_pygame.surfarray.make_surface.return_value = mock_surface

        config = DisplayConfig(scale_factor=1)
        window = self.DisplayWindow(config)
        mock_pygame.reset_mock()

        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        mock_pygame.surfarray.make_surface.return_value = mock_surface
        window.show_frame(frame)

        # At 1x scale, transform.scale should not be called
        mock_pygame.transform.scale.assert_not_called()

    def test_show_frame_noop_when_closed(self):
        """show_frame does nothing when window is closed."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)
        window.close()
        mock_pygame.reset_mock()

        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        # Should not raise
        window.show_frame(frame)
        # surfarray should not be called after close
        mock_pygame.surfarray.make_surface.assert_not_called()


class TestClose:
    """Tests for close method."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.DisplayWindow = _import_display_window()

    def test_close_sets_is_open_false(self):
        """close() sets is_open to False."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)
        assert window.is_open is True

        window.close()
        assert window.is_open is False

    def test_close_calls_pygame_quit(self):
        """close() calls pygame.quit()."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)
        window.close()

        mock_pygame.quit.assert_called_once()

    def test_close_idempotent(self):
        """Calling close() twice does not error."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)
        window.close()
        window.close()

        # pygame.quit should only be called once
        mock_pygame.quit.assert_called_once()


class TestPollEvents:
    """Tests for poll_events method."""

    def setup_method(self):
        mock_pygame.reset_mock()
        self.DisplayWindow = _import_display_window()

    def test_poll_events_returns_events(self):
        """poll_events returns the list of pygame events."""
        mock_event = MagicMock()
        mock_event.type = 0  # Not QUIT
        mock_pygame.event.get.return_value = [mock_event]
        mock_pygame.QUIT = 256

        config = DisplayConfig()
        window = self.DisplayWindow(config)
        events = window.poll_events()

        assert len(events) == 1
        mock_pygame.event.get.assert_called_once()

    def test_poll_events_handles_quit(self):
        """poll_events sets is_open to False on QUIT event."""
        mock_pygame.QUIT = 256
        mock_event = MagicMock()
        mock_event.type = 256  # QUIT

        mock_pygame.event.get.return_value = [mock_event]

        config = DisplayConfig()
        window = self.DisplayWindow(config)
        window.poll_events()

        assert window.is_open is False

    def test_poll_events_empty_when_closed(self):
        """poll_events returns empty list when window is closed."""
        config = DisplayConfig()
        window = self.DisplayWindow(config)
        window.close()

        events = window.poll_events()
        assert events == []
