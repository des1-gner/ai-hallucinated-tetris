"""Display window for rendering game frames using pygame."""

from typing import List

import numpy as np
import pygame

from src.data_models import DisplayConfig


class DisplayWindow:
    """Native desktop window for game display using pygame.

    Renders 256x256 RGB frames with configurable integer upscaling (1x-4x).
    """

    def __init__(self, config: DisplayConfig) -> None:
        """Initialize pygame window at configured scale.

        Args:
            config: Display configuration with scale_factor, window_title, target_fps.
        """
        self._config = config
        self._scale_factor = max(1, min(4, config.scale_factor))
        self._base_size = 256
        self._window_size = self._base_size * self._scale_factor
        self._is_open = False

        pygame.init()
        self._screen = pygame.display.set_mode(
            (self._window_size, self._window_size)
        )
        pygame.display.set_caption(config.window_title)
        self._clock = pygame.time.Clock()
        self._is_open = True

    def show_frame(self, frame: np.ndarray) -> None:
        """Display a 256x256 RGB frame with current upscale factor.

        Uses pygame.transform.scale for integer upscaling (nearest-neighbor
        for pixel art look).

        Args:
            frame: A numpy array of shape (256, 256, 3) with dtype uint8,
                   representing an RGB image.

        Raises:
            ValueError: If frame shape is not (256, 256, 3) or dtype is not uint8.
        """
        if not self._is_open:
            return

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Expected frame shape (H, W, 3), got {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError(
                f"Expected frame dtype uint8, got {frame.dtype}"
            )

        # Create pygame surface from numpy array
        # pygame expects (width, height, channels) but surfarray uses (width, height)
        # We transpose because pygame.surfarray expects (width, height, 3)
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))

        # Scale to window size
        if surface.get_size() != (self._window_size, self._window_size):
            scaled_surface = pygame.transform.scale(
                surface, (self._window_size, self._window_size)
            )
        else:
            scaled_surface = surface

        self._screen.blit(scaled_surface, (0, 0))
        pygame.display.flip()

    def poll_events(self) -> List[pygame.event.Event]:
        """Process and return pygame events.

        Returns:
            List of pygame events from this frame.
        """
        if not self._is_open:
            return []

        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                self._is_open = False
        return events

    def close(self) -> None:
        """Shut down pygame display and free resources."""
        if self._is_open:
            self._is_open = False
            pygame.quit()

    @property
    def is_open(self) -> bool:
        """Whether the window is still active."""
        return self._is_open

    @property
    def scale_factor(self) -> int:
        """Current upscale factor."""
        return self._scale_factor

    @property
    def window_size(self) -> int:
        """Current window size in pixels (width and height are equal)."""
        return self._window_size
