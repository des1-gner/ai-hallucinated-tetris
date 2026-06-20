"""Unit tests for TrainingMonitor divergence detection and metric logging."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.training.monitoring import TrainingMonitor, DivergenceError


class TestMovingAverage:
    """Tests for moving average computation."""

    def test_empty_returns_zero(self, tmp_path):
        """Moving average is 0.0 when no losses recorded."""
        monitor = TrainingMonitor(log_dir=tmp_path, window_size=5)
        assert monitor.get_moving_average() == 0.0

    def test_single_value(self, tmp_path):
        """Moving average of a single value is that value."""
        monitor = TrainingMonitor(log_dir=tmp_path, window_size=5)
        monitor.record_loss(2.0, step=1)
        assert monitor.get_moving_average() == 2.0

    def test_multiple_values_within_window(self, tmp_path):
        """Moving average is mean of all recorded values when under window size."""
        monitor = TrainingMonitor(log_dir=tmp_path, window_size=5)
        for i, loss in enumerate([1.0, 2.0, 3.0], start=1):
            monitor.record_loss(loss, step=i)
        assert monitor.get_moving_average() == pytest.approx(2.0)

    def test_window_full(self, tmp_path):
        """Moving average computed correctly when window is full."""
        monitor = TrainingMonitor(log_dir=tmp_path, window_size=4)
        for i, loss in enumerate([1.0, 2.0, 3.0, 4.0], start=1):
            monitor.record_loss(loss, step=i)
        assert monitor.get_moving_average() == pytest.approx(2.5)

    def test_oldest_values_evicted(self, tmp_path):
        """When window overflows, oldest values are dropped from the average."""
        monitor = TrainingMonitor(log_dir=tmp_path, window_size=3)
        # Fill window: [1.0, 2.0, 3.0] -> avg = 2.0
        for i, loss in enumerate([1.0, 2.0, 3.0], start=1):
            monitor.record_loss(loss, step=i)
        assert monitor.get_moving_average() == pytest.approx(2.0)

        # Add 6.0 -> evicts 1.0 -> [2.0, 3.0, 6.0] -> avg = 11/3
        monitor.record_loss(6.0, step=4)
        assert monitor.get_moving_average() == pytest.approx(11.0 / 3.0)


class TestDivergenceDetection:
    """Tests for divergence detection when loss exceeds threshold."""

    def test_divergence_detected_when_threshold_exceeded(self, tmp_path):
        """DivergenceError raised when loss > threshold × moving_avg."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=5,
        )
        # Fill window with stable losses
        for i in range(5):
            monitor.record_loss(1.0, step=i + 1)
        # avg = 1.0, threshold = 10.0. Loss of 11.0 should trigger.
        with pytest.raises(DivergenceError) as exc_info:
            monitor.record_loss(11.0, step=6)
        assert exc_info.value.step == 6
        assert exc_info.value.loss == 11.0
        assert exc_info.value.moving_avg == pytest.approx(1.0)

    def test_divergence_at_exact_threshold_not_triggered(self, tmp_path):
        """Loss exactly at threshold (10× avg) does NOT trigger divergence."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=5,
        )
        for i in range(5):
            monitor.record_loss(1.0, step=i + 1)
        # 10.0 == 10 × 1.0 -> not strictly greater, should NOT raise
        monitor.record_loss(10.0, step=6)  # Should not raise

    def test_no_false_positive_normal_training(self, tmp_path):
        """Normal fluctuations in loss don't trigger divergence."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=5,
        )
        # Simulate normal decreasing loss
        losses = [2.0, 1.8, 1.5, 1.3, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6]
        for i, loss in enumerate(losses, start=1):
            monitor.record_loss(loss, step=i)  # Should not raise

    def test_no_false_positive_gradual_increase(self, tmp_path):
        """Gradual loss increase within threshold doesn't trigger."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=5,
        )
        # Losses that grow but stay within 10x of moving average
        losses = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        for i, loss in enumerate(losses, start=1):
            monitor.record_loss(loss, step=i)  # Should not raise

    def test_divergence_not_checked_until_window_full(self, tmp_path):
        """No divergence check when fewer than window_size values recorded."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=5,
        )
        # Even a huge spike at step 1 shouldn't trigger (window not full)
        monitor.record_loss(1.0, step=1)
        monitor.record_loss(1.0, step=2)
        monitor.record_loss(1.0, step=3)
        monitor.record_loss(1.0, step=4)
        # Window has 4 values, not yet full (size=5). Huge spike should be fine.
        monitor.record_loss(1000.0, step=5)  # Should NOT raise

    def test_divergence_error_message_format(self, tmp_path):
        """DivergenceError message includes step, loss, avg, and ratio."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=10.0,
            window_size=3,
        )
        for i in range(3):
            monitor.record_loss(2.0, step=i + 1)
        with pytest.raises(DivergenceError) as exc_info:
            monitor.record_loss(25.0, step=4)
        msg = str(exc_info.value)
        assert "step 4" in msg
        assert "25.0000" in msg
        assert "2.0000" in msg

    def test_custom_threshold_factor(self, tmp_path):
        """Custom divergence_threshold_factor is respected."""
        monitor = TrainingMonitor(
            log_dir=tmp_path,
            divergence_threshold_factor=2.0,
            window_size=3,
        )
        for i in range(3):
            monitor.record_loss(1.0, step=i + 1)
        # With factor=2.0, loss > 2.0 should trigger
        with pytest.raises(DivergenceError):
            monitor.record_loss(2.5, step=4)


class TestShouldLog:
    """Tests for should_log interval boundary logic."""

    def test_step_zero_not_logged(self, tmp_path):
        """Step 0 is never logged."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=1000)
        assert monitor.should_log(0) is False

    def test_at_interval(self, tmp_path):
        """Steps at exact multiples of log_interval return True."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=1000)
        assert monitor.should_log(1000) is True
        assert monitor.should_log(2000) is True
        assert monitor.should_log(3000) is True

    def test_between_intervals(self, tmp_path):
        """Steps between intervals return False."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=1000)
        assert monitor.should_log(1) is False
        assert monitor.should_log(500) is False
        assert monitor.should_log(999) is False
        assert monitor.should_log(1001) is False

    def test_custom_interval(self, tmp_path):
        """Custom log_interval is respected."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=50)
        assert monitor.should_log(50) is True
        assert monitor.should_log(100) is True
        assert monitor.should_log(49) is False
        assert monitor.should_log(51) is False


class TestMetricLogging:
    """Tests for TensorBoard metric logging."""

    def test_log_metrics_calls_tensorboard(self, tmp_path):
        """log_metrics writes scalar values to TensorBoard writer."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=100)
        # Record some metrics
        metrics = {"train/loss": 0.5, "eval/fid": 12.3, "eval/lpips": 0.02}
        monitor.log_metrics(metrics, step=100)

        # Verify the writer was called (check event files exist)
        event_files = list(tmp_path.glob("events.out.tfevents.*"))
        assert len(event_files) > 0
        monitor.close()

    def test_log_metrics_empty_dict(self, tmp_path):
        """log_metrics with empty dict does not crash."""
        monitor = TrainingMonitor(log_dir=tmp_path, log_interval=100)
        monitor.log_metrics({}, step=100)  # Should not raise
        monitor.close()
