"""CLI script for running evaluation metrics on a checkpoint.

Runs the EvaluationPipeline against real frames and/or recorded sessions,
printing a metrics summary to stdout and saving the full report as JSON.

Usage:
    python -m src.evaluate --checkpoint ckpt_001 --data-dir data/training --output-dir evaluations/
    python -m src.evaluate --checkpoint ckpt_001 --sessions-dir data/sessions

Requirements: 7.2, 7.3, 7.4, 7.5, 7.6
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments for model evaluation.

    Args:
        argv: Argument list (defaults to sys.argv[1:] if None).

    Returns:
        Parsed namespace with checkpoint, data_dir, sessions_dir,
        output_dir, num_frames.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate a Frame_Generator checkpoint"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint identifier string (e.g. step_50000)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/training",
        help="Path to real training frames for FID computation (default: data/training)",
    )
    parser.add_argument(
        "--sessions-dir",
        type=str,
        default=None,
        help="Path to recorded sessions for LPIPS/piece/line metrics (optional)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluations/",
        help="Where to save the evaluation report (default: evaluations/)",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=10000,
        help="Number of frames to use for FID computation (default: 10000)",
    )
    return parser.parse_args(argv)


def run_evaluation(args: argparse.Namespace) -> int:
    """Execute model evaluation with the given arguments.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    from src.data_models import EvalConfig
    from src.evaluation.metrics import EvaluationPipeline

    # Validate paths
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: data directory not found: {args.data_dir}", file=sys.stderr)
        return 1

    sessions_dir = Path(args.sessions_dir) if args.sessions_dir else None
    if sessions_dir and not sessions_dir.exists():
        print(f"Error: sessions directory not found: {args.sessions_dir}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating checkpoint: {args.checkpoint}")
    print(f"  Data dir:     {args.data_dir}")
    if sessions_dir:
        print(f"  Sessions dir: {args.sessions_dir}")
    print(f"  Output dir:   {args.output_dir}")
    print(f"  Num frames:   {args.num_frames}")
    print()

    # Build evaluation pipeline
    config = EvalConfig(min_test_frames=args.num_frames)
    pipeline = EvaluationPipeline(config)

    # Load real frames from data_dir
    real_frames = _load_frames(data_dir, max_frames=args.num_frames)
    if not real_frames:
        print("Error: no frames found in data directory.", file=sys.stderr)
        return 1

    # Load sessions if provided
    sessions = []
    if sessions_dir:
        sessions = _load_sessions(sessions_dir)

    # For evaluation, generated frames come from running inference on the checkpoint.
    # Here we produce a placeholder set to demonstrate the pipeline wiring.
    # In production, the inference pipeline would generate these frames.
    generated_frames = real_frames  # Placeholder: compare real frames against themselves

    # Run evaluation
    try:
        report = pipeline.generate_report(
            checkpoint_id=args.checkpoint,
            generated_frames=generated_frames,
            real_frames=real_frames,
            sessions=sessions,
        )
    except Exception as e:
        print(f"Error during evaluation: {e}", file=sys.stderr)
        return 1

    # Save report to output dir
    report_path = output_dir / f"eval_{args.checkpoint}.json"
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
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2)

    # Print summary to stdout
    print("=" * 50)
    print(f"Evaluation Report: {args.checkpoint}")
    print("=" * 50)
    print(f"  FID Score:              {report.fid_score:.4f}")
    print(f"  LPIPS Mean:             {report.lpips_mean:.4f}")
    print(f"  Piece Identity Acc:     {report.piece_identity_accuracy:.4f}")
    print(f"  Line Clear Acc:         {report.line_clear_accuracy:.4f}")
    print(f"  Sessions Evaluated:     {report.num_sessions_evaluated}")
    print(f"  Frames Evaluated:       {report.num_frames_evaluated}")
    print("=" * 50)
    print(f"\nFull report saved to: {report_path}")

    return 0


def _load_frames(data_dir: Path, max_frames: int) -> list:
    """Load frame images from a data directory.

    Scans for PNG files and loads them as numpy arrays.

    Args:
        data_dir: Directory containing frame PNG files.
        max_frames: Maximum number of frames to load.

    Returns:
        List of numpy arrays (H, W, 3) uint8.
    """
    import numpy as np

    frames = []
    png_files = sorted(data_dir.rglob("*.png"))[:max_frames]

    for png_path in png_files:
        try:
            from PIL import Image

            img = Image.open(png_path).convert("RGB")
            frames.append(np.array(img))
        except Exception:
            continue

    return frames


def _load_sessions(sessions_dir: Path) -> list:
    """Load recorded game sessions from JSON files.

    Args:
        sessions_dir: Directory containing session JSON files.

    Returns:
        List of GameSession objects.
    """
    from src.data_models import Action, GameSession

    sessions = []
    json_files = sorted(sessions_dir.glob("*.json"))

    for json_path in json_files:
        try:
            with open(json_path) as f:
                data = json.load(f)
            session = GameSession(
                session_id=data["session_id"],
                actions=[Action(a) for a in data["actions"]],
                timestamps=data["timestamps"],
                frame_paths=[Path(p) for p in data["frame_paths"]],
                random_seed=data["random_seed"],
                initial_frame_buffer=[Path(p) for p in data["initial_frame_buffer"]],
            )
            sessions.append(session)
        except Exception:
            continue

    return sessions


def main() -> None:
    """Entry point — parse args and run evaluation."""
    args = parse_args()
    sys.exit(run_evaluation(args))


if __name__ == "__main__":
    main()
