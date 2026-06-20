"""Training monitoring: divergence detection and metric logging.

Tracks training loss over a sliding window and halts if divergence is detected.
Logs metrics (loss, FID, LPIPS) to TensorBoard at configurable intervals.
"""

from collections import deque
from pathlib import Path
from typing import Optional

from torch.utils.tensorboard import SummaryWriter


class DivergenceError(Exception):
    """Raised when training loss diverges beyond threshold."""

    def __init__(self, step: int, loss: float, moving_avg: float) -> None:
        self.step = step
        self.loss = loss
        self.moving_avg = moving_avg
        super().__init__(
            f"Training diverged at step {step}: loss={loss:.4f}, "
            f"moving_avg={moving_avg:.4f}, ratio={loss / moving_avg:.1f}x"
        )


class TrainingMonitor:
    """Monitors training metrics and detects divergence.

    Uses a ring buffer (deque) to track the last `window_size` loss values.
    Divergence is only checked once the window is full (at least `window_size`
    values have been recorded). If the current loss exceeds
    `divergence_threshold_factor` × moving average, a DivergenceError is raised.

    Metrics are logged to TensorBoard every `log_interval` steps.
    """

    def __init__(
        self,
        log_dir: Path,
        divergence_threshold_factor: float = 10.0,
        window_size: int = 1000,
        log_interval: int = 1000,
    ) -> None:
        """
        Args:
            log_dir: TensorBoard log directory.
            divergence_threshold_factor: Halt if loss > factor × moving_avg.
            window_size: Number of recent steps for moving average.
            log_interval: How often to log metrics (in steps).
        """
        self.divergence_threshold_factor = divergence_threshold_factor
        self.window_size = window_size
        self.log_interval = log_interval

        self._losses: deque = deque(maxlen=window_size)
        self._running_sum: float = 0.0
        self._writer: SummaryWriter = SummaryWriter(log_dir=str(log_dir))

    def record_loss(self, loss: float, step: int) -> None:
        """Record a loss value. Raises DivergenceError if divergence detected.

        Divergence is only checked after the window is full (i.e., at least
        `window_size` values have been recorded).

        Args:
            loss: The current training loss value.
            step: The current training step number.

        Raises:
            DivergenceError: If loss exceeds threshold × moving average.
        """
        # Check divergence before adding current loss to the window,
        # but only if the window is already full.
        if len(self._losses) == self.window_size:
            moving_avg = self.get_moving_average()
            if moving_avg > 0 and loss > self.divergence_threshold_factor * moving_avg:
                raise DivergenceError(step=step, loss=loss, moving_avg=moving_avg)

        # If the deque is at capacity, the oldest value will be evicted.
        if len(self._losses) == self.window_size:
            evicted = self._losses[0]
            self._running_sum -= evicted

        self._losses.append(loss)
        self._running_sum += loss

    def log_metrics(self, metrics: dict, step: int) -> None:
        """Log metrics to TensorBoard.

        Metrics dict keys are used as TensorBoard tags. Common tags:
        - "train/loss"
        - "eval/fid"
        - "eval/lpips"

        Args:
            metrics: Dictionary mapping tag names to scalar values.
            step: The current training step number.
        """
        for tag, value in metrics.items():
            self._writer.add_scalar(tag, value, global_step=step)
        self._writer.flush()

    def get_moving_average(self) -> float:
        """Return current moving average loss.

        Returns:
            The mean of the values currently in the window, or 0.0 if empty.
        """
        if len(self._losses) == 0:
            return 0.0
        return self._running_sum / len(self._losses)

    def should_log(self, step: int) -> bool:
        """Return True if metrics should be logged at this step.

        Logging happens every `log_interval` steps. Step 0 is not logged.

        Args:
            step: The current training step number.

        Returns:
            True if step > 0 and step is a multiple of log_interval.
        """
        return step > 0 and step % self.log_interval == 0

    def close(self) -> None:
        """Close the TensorBoard writer and release resources."""
        self._writer.close()
