"""Evaluation Pipeline: FID, LPIPS, piece-identity, and line-clear metrics.

Computes visual consistency metrics on recorded game sessions and
generated frame distributions. Produces structured EvaluationReport
saved as JSON to the evaluations/ directory.

Requirements: 7.2, 7.3, 7.4, 7.5, 7.6
"""

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from scipy import linalg

from src.data_models import EvalConfig, EvaluationReport, GameSession

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """Computes FID, LPIPS, piece-identity, and line-clear metrics.

    Validates: Requirements 7.2, 7.3, 7.4, 7.5, 7.6
    """

    def __init__(self, config: EvalConfig) -> None:
        """Initialize the evaluation pipeline.

        Args:
            config: Evaluation configuration specifying thresholds and minimums.
        """
        self.config = config
        self._lpips_model: Optional[object] = None

    def _get_lpips_model(self) -> object:
        """Lazy-load the LPIPS model to avoid overhead when not needed."""
        if self._lpips_model is None:
            import lpips

            self._lpips_model = lpips.LPIPS(net="alex")
            self._lpips_model.eval()
        return self._lpips_model

    def compute_fid(
        self, generated_frames: List[np.ndarray], real_frames: List[np.ndarray]
    ) -> float:
        """Compute Fréchet Inception Distance between generated and real frame distributions.

        Uses pixel-level statistics (flattened frames) as feature representation.
        A full implementation would use InceptionV3 features; this version computes
        FID on raw pixel statistics for environments without pre-trained Inception weights.

        Validates: Requirements 7.2

        Args:
            generated_frames: List of generated frames, each (256, 256, 3) uint8 numpy arrays.
            real_frames: List of real frames from the Data_Engine, each (256, 256, 3) uint8.

        Returns:
            FID score (non-negative float). Lower is better.

        Raises:
            ValueError: If either frame list is empty or frames have wrong shape.
        """
        if not generated_frames or not real_frames:
            raise ValueError("Both generated_frames and real_frames must be non-empty.")

        # Flatten and normalize frames to [0, 1] for feature extraction
        gen_features = self._extract_features(generated_frames)
        real_features = self._extract_features(real_frames)

        # Compute mean and covariance for both distributions
        mu_gen = np.mean(gen_features, axis=0)
        mu_real = np.mean(real_features, axis=0)
        sigma_gen = np.cov(gen_features, rowvar=False)
        sigma_real = np.cov(real_features, rowvar=False)

        # Compute Fréchet distance
        fid = self._frechet_distance(mu_gen, sigma_gen, mu_real, sigma_real)
        return float(fid)

    def _extract_features(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract feature vectors from frames using downsampled pixel statistics.

        For tractability without InceptionV3, we downsample each frame to 8x8
        and flatten, giving a 192-dimensional feature vector per frame.

        Args:
            frames: List of (256, 256, 3) uint8 numpy arrays.

        Returns:
            Feature matrix of shape (num_frames, feature_dim).
        """
        features = []
        for frame in frames:
            # Downsample to 8x8 by block averaging
            h, w, c = frame.shape
            block_h, block_w = h // 8, w // 8
            downsampled = frame[: block_h * 8, : block_w * 8].reshape(
                8, block_h, 8, block_w, c
            ).mean(axis=(1, 3))
            # Normalize to [0, 1] and flatten
            feature = downsampled.flatten().astype(np.float64) / 255.0
            features.append(feature)
        return np.array(features)

    def _frechet_distance(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """Compute the Fréchet distance between two multivariate Gaussians.

        FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1 @ sigma2))

        Args:
            mu1: Mean of first distribution.
            sigma1: Covariance of first distribution.
            mu2: Mean of second distribution.
            sigma2: Covariance of second distribution.

        Returns:
            Fréchet distance (non-negative float).
        """
        diff = mu1 - mu2
        # Compute sqrt of product of covariances
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

        # Handle numerical instability: if result has imaginary component, take real part
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = float(np.dot(diff, diff) + np.trace(sigma1 + sigma2 - 2.0 * covmean))
        # FID should be non-negative; clamp to handle floating-point errors
        return max(0.0, fid)

    def compute_lpips(self, frame_sequences: List[List[np.ndarray]]) -> float:
        """Compute average LPIPS between consecutive frames across sessions.

        Measures temporal consistency: lower LPIPS means smoother transitions.

        Validates: Requirements 7.3

        Args:
            frame_sequences: List of sessions, where each session is a list of
                frames (256, 256, 3) uint8 numpy arrays. Should have at least
                config.min_sessions sessions with config.min_frames_per_session frames each.

        Returns:
            Average LPIPS score (float in [0, 1] range for normalized images).

        Raises:
            ValueError: If no valid frame pairs are found.
        """
        lpips_model = self._get_lpips_model()
        total_lpips = 0.0
        total_pairs = 0

        for sequence in frame_sequences:
            if len(sequence) < 2:
                continue

            for i in range(len(sequence) - 1):
                frame_a = self._frame_to_tensor(sequence[i])
                frame_b = self._frame_to_tensor(sequence[i + 1])

                with torch.no_grad():
                    distance = lpips_model(frame_a, frame_b)

                total_lpips += distance.item()
                total_pairs += 1

        if total_pairs == 0:
            raise ValueError("No valid consecutive frame pairs found in sequences.")

        return total_lpips / total_pairs

    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        """Convert a uint8 numpy frame to a normalized torch tensor for LPIPS.

        LPIPS expects tensors in [-1, 1] range with shape (1, 3, H, W).

        Args:
            frame: (H, W, 3) uint8 numpy array.

        Returns:
            (1, 3, H, W) float32 tensor in [-1, 1].
        """
        # Normalize from [0, 255] to [-1, 1]
        tensor = torch.from_numpy(frame).float() / 127.5 - 1.0
        # Rearrange from (H, W, C) to (1, C, H, W)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        return tensor

    def compute_piece_identity(self, sessions: List[GameSession]) -> float:
        """Measure piece-shape preservation across consecutive non-rotation frames.

        This is a stub implementation. The real version requires a trained piece
        classifier with >=95% accuracy on Data_Engine validation frames (Req 7.4).
        Returns a placeholder value indicating the metric is not yet computed.

        Validates: Requirements 7.4

        Args:
            sessions: List of GameSession objects to evaluate.

        Returns:
            Piece-identity accuracy as a float in [0, 1]. Currently returns -1.0
            as a sentinel indicating the metric requires a trained classifier.
        """
        logger.warning(
            "compute_piece_identity: Using placeholder implementation. "
            "Real implementation requires a trained piece classifier with >=95%% accuracy."
        )
        # Placeholder: return -1.0 to indicate metric not yet available
        return -1.0

    def compute_line_clear_accuracy(self, sessions: List[GameSession]) -> float:
        """Compare line-clear events in generated sequences vs ground-truth replays.

        This is a stub implementation. The real version requires replaying action
        sequences through the Data_Engine and comparing detected line-clear events
        in the generated frames against ground-truth events (Req 7.5).

        Validates: Requirements 7.5

        Args:
            sessions: List of GameSession objects to evaluate.

        Returns:
            Line-clear accuracy as a float in [0, 1]. Currently returns -1.0
            as a sentinel indicating the metric requires Data_Engine replay.
        """
        logger.warning(
            "compute_line_clear_accuracy: Using placeholder implementation. "
            "Real implementation requires replaying actions through Data_Engine."
        )
        # Placeholder: return -1.0 to indicate metric not yet available
        return -1.0

    def generate_report(
        self,
        checkpoint_id: str,
        generated_frames: List[np.ndarray],
        real_frames: List[np.ndarray],
        sessions: List[GameSession],
    ) -> EvaluationReport:
        """Run all metrics and produce a structured evaluation report.

        Calls compute_fid, compute_lpips, compute_piece_identity, and
        compute_line_clear_accuracy, then assembles an EvaluationReport
        and saves it as JSON to evaluations/eval_<checkpoint_id>.json.

        Validates: Requirements 7.6

        Args:
            checkpoint_id: Identifier of the model checkpoint being evaluated.
            generated_frames: List of generated frames for FID computation.
            real_frames: List of real frames for FID computation.
            sessions: List of GameSession objects containing frame sequences.

        Returns:
            EvaluationReport with all computed metric values.
        """
        logger.info(f"Starting evaluation for checkpoint: {checkpoint_id}")

        # Compute FID
        fid_score = self.compute_fid(generated_frames, real_frames)
        logger.info(f"FID score: {fid_score:.4f}")

        # Build frame sequences from sessions for LPIPS
        frame_sequences = self._build_frame_sequences(sessions, generated_frames)

        # Compute LPIPS
        lpips_mean = self.compute_lpips(frame_sequences)
        logger.info(f"LPIPS mean: {lpips_mean:.4f}")

        # Compute piece-identity (stub)
        piece_identity = self.compute_piece_identity(sessions)
        logger.info(f"Piece-identity accuracy: {piece_identity:.4f}")

        # Compute line-clear accuracy (stub)
        line_clear = self.compute_line_clear_accuracy(sessions)
        logger.info(f"Line-clear accuracy: {line_clear:.4f}")

        # Count frames evaluated
        num_frames = len(generated_frames)
        num_sessions = len(sessions)

        report = EvaluationReport(
            checkpoint_id=checkpoint_id,
            fid_score=fid_score,
            lpips_mean=lpips_mean,
            piece_identity_accuracy=piece_identity,
            line_clear_accuracy=line_clear,
            num_sessions_evaluated=num_sessions,
            num_frames_evaluated=num_frames,
        )

        # Save report as JSON
        self._save_report(report, checkpoint_id)

        logger.info(f"Evaluation complete for checkpoint: {checkpoint_id}")
        return report

    def _build_frame_sequences(
        self, sessions: List[GameSession], generated_frames: List[np.ndarray]
    ) -> List[List[np.ndarray]]:
        """Build frame sequences for LPIPS from sessions and generated frames.

        If sessions have frame data available, use them. Otherwise, split
        generated_frames into sequences based on session count.

        Args:
            sessions: List of GameSession objects.
            generated_frames: All generated frames.

        Returns:
            List of frame sequences (list of lists of numpy arrays).
        """
        if not sessions or not generated_frames:
            return [generated_frames] if generated_frames else []

        # Split generated frames evenly across sessions
        num_sessions = len(sessions)
        frames_per_session = max(1, len(generated_frames) // num_sessions)
        sequences = []
        for i in range(num_sessions):
            start = i * frames_per_session
            end = start + frames_per_session
            if start < len(generated_frames):
                sequences.append(generated_frames[start:end])

        # Add any remaining frames to the last sequence
        remaining_start = num_sessions * frames_per_session
        if remaining_start < len(generated_frames) and sequences:
            sequences[-1].extend(generated_frames[remaining_start:])

        return sequences

    def _save_report(self, report: EvaluationReport, checkpoint_id: str) -> Path:
        """Save evaluation report as JSON to evaluations/ directory.

        Args:
            report: The evaluation report to save.
            checkpoint_id: Used to construct the filename.

        Returns:
            Path to the saved JSON file.
        """
        output_dir = Path("evaluations")
        output_dir.mkdir(parents=True, exist_ok=True)

        filename = f"eval_{checkpoint_id}.json"
        output_path = output_dir / filename

        report_dict = {
            "checkpoint_id": report.checkpoint_id,
            "fid_score": report.fid_score,
            "lpips_mean": report.lpips_mean,
            "piece_identity_accuracy": report.piece_identity_accuracy,
            "line_clear_accuracy": report.line_clear_accuracy,
            "num_sessions_evaluated": report.num_sessions_evaluated,
            "num_frames_evaluated": report.num_frames_evaluated,
            "game_over_fid_score": report.game_over_fid_score,
        }

        with open(output_path, "w") as f:
            json.dump(report_dict, f, indent=2)

        logger.info(f"Report saved to: {output_path}")
        return output_path
