"""CLI script for synthetic training data generation.

Runs the Data_Engine to produce training datasets with configurable
gameplay policies.

Usage:
    python -m src.generate_data --output-dir data/training --sessions 1000 --policies random,heuristic

Requirements: 1.2, 1.3, 1.4
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments for data generation.

    Args:
        argv: Argument list (defaults to sys.argv[1:] if None).

    Returns:
        Parsed namespace with output_dir, sessions, policies, seed, workers.
    """
    parser = argparse.ArgumentParser(
        description="Generate synthetic Tetris training data"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/training",
        help="Output directory for generated dataset (default: data/training)",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=100,
        help="Number of game sessions to generate (default: 100)",
    )
    parser.add_argument(
        "--policies",
        type=str,
        default="random,heuristic",
        help="Comma-separated list of policies: random, heuristic, recorded (default: random,heuristic)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base random seed for reproducibility (default: random)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "--frame-size",
        type=int,
        default=64,
        choices=[64, 256],
        help="Frame resolution: 64 (fast training) or 256 (full quality). Default: 64",
    )
    return parser.parse_args(argv)


def run_generation(args: argparse.Namespace) -> int:
    """Execute dataset generation with the given arguments.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    from src.data_models import DataEngineConfig
    from src.data_engine.generator import generate_dataset

    # Parse policies
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if not policies:
        print("Error: at least one policy must be specified.", file=sys.stderr)
        return 1

    valid_policies = {"random", "heuristic", "recorded"}
    for p in policies:
        if p not in valid_policies:
            print(
                f"Error: unknown policy '{p}'. "
                f"Supported: {sorted(valid_policies)}",
                file=sys.stderr,
            )
            return 1

    # Build config
    config = DataEngineConfig(
        policies=policies,
        output_dir=Path(args.output_dir),
        frame_size=args.frame_size,
    )

    print(f"Generating {args.sessions} sessions...")
    print(f"  Policies: {', '.join(policies)}")
    print(f"  Output:   {args.output_dir}")
    if args.seed is not None:
        print(f"  Seed:     {args.seed}")
    print()

    # Run generation
    start_time = time.time()
    manifest = generate_dataset(
        config=config,
        num_sessions=args.sessions,
        num_workers=args.workers,
        base_seed=args.seed,
    )
    elapsed = time.time() - start_time

    # Print summary
    print("Generation complete!")
    print(f"  Time:       {elapsed:.1f}s")
    print(f"  Sessions:   {manifest.total_sessions}")
    print(f"  Tuples:     {manifest.total_tuples}")
    print(f"  Output dir: {manifest.output_dir}")
    print()
    print("Frames per policy:")
    for policy, count in sorted(manifest.frames_per_policy.items()):
        print(f"  {policy}: {count}")

    return 0


def main() -> None:
    """Entry point — parse args and run generation."""
    args = parse_args()
    sys.exit(run_generation(args))


if __name__ == "__main__":
    main()
