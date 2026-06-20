"""CLI script for training the Frame_Generator model.

Launches the TrainingPipeline with TensorBoard logging via TrainingMonitor.

Usage:
    python -m src.train --data-dir data/training --output-dir checkpoints --max-steps 100000
    python -m src.train --resume checkpoints/step_50000

Requirements: 3.1, 3.3, 3.4, 3.5
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments for model training.

    Args:
        argv: Argument list (defaults to sys.argv[1:] if None).

    Returns:
        Parsed namespace with data_dir, output_dir, batch_size, lr, max_steps,
        resume, log_dir.
    """
    parser = argparse.ArgumentParser(
        description="Train the Frame_Generator diffusion model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to JSON config file with training parameters (optional)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/training",
        help="Path to training data directory (default: data/training)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint output directory (default: checkpoints)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Mini-batch size (default: 8)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500000,
        help="Maximum training steps (default: 500000)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint directory to resume from (optional)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="runs/",
        help="TensorBoard log directory (default: runs/)",
    )
    parser.add_argument(
        "--small-model",
        action="store_true",
        help="Use a smaller model config suitable for Apple Silicon / CPU training",
    )
    return parser.parse_args(argv)


def run_training(args: argparse.Namespace) -> int:
    """Execute model training with the given arguments.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 for success, 1 for error).
    """
    from src.data_models import ModelConfig, TrainingConfig
    from src.training.monitoring import TrainingMonitor
    from src.training.pipeline import TrainingPipeline

    # Load JSON config if provided, then override with explicit CLI args
    config_overrides: dict = {}
    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"Error: config file not found: {args.config}", file=sys.stderr)
            return 1
        with open(config_path) as f:
            config_overrides = json.load(f)

    # Build TrainingConfig from defaults + JSON overrides + CLI args
    if args.small_model:
        # Small model for Apple Silicon / CPU: 64×64, 32 base channels, fewer blocks
        model_config = ModelConfig(
            image_size=64,
            in_channels=3,
            context_channels=12,
            model_channels=32,
            channel_mult=(1, 2, 4),
            num_res_blocks=1,
            attention_resolutions=(16, 8),
            action_embed_dim=32,
            num_actions=6,
            dropout=0.0,
            use_fp16=False,
        )
    else:
        model_config = ModelConfig(**config_overrides.get("model", {}))

    training_config = TrainingConfig(
        model=model_config,
        batch_size=config_overrides.get("batch_size", args.batch_size),
        learning_rate=config_overrides.get("learning_rate", args.lr),
        max_train_steps=config_overrides.get("max_train_steps", args.max_steps),
        output_dir=Path(args.output_dir),
        data_dir=Path(args.data_dir),
    )

    # CLI args take explicit precedence over JSON config
    if args.batch_size != 8 or "batch_size" not in config_overrides:
        training_config.batch_size = args.batch_size
    if args.lr != 1e-4 or "learning_rate" not in config_overrides:
        training_config.learning_rate = args.lr
    if args.max_steps != 500000 or "max_train_steps" not in config_overrides:
        training_config.max_train_steps = args.max_steps

    # Set up TensorBoard logging via TrainingMonitor
    monitor = TrainingMonitor(
        log_dir=Path(args.log_dir),
        divergence_threshold_factor=training_config.divergence_threshold_factor,
        log_interval=training_config.log_interval,
    )

    print("Starting training...")
    print(f"  Data dir:    {training_config.data_dir}")
    print(f"  Output dir:  {training_config.output_dir}")
    print(f"  Batch size:  {training_config.batch_size}")
    print(f"  LR:          {training_config.learning_rate}")
    print(f"  Max steps:   {training_config.max_train_steps}")
    print(f"  Log dir:     {args.log_dir}")
    if args.resume:
        print(f"  Resuming:    {args.resume}")
    print()

    # Build dataloader from training data
    from src.training.dataset import create_dataloader

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: data directory not found: {args.data_dir}", file=sys.stderr)
        monitor.close()
        return 1

    print("Loading training data...")
    dataloader = create_dataloader(
        data_dir=data_dir,
        split="train",
        batch_size=training_config.batch_size,
        val_size=training_config.validation_set_size,
        num_workers=0,  # Use 0 for compatibility; increase if needed
        seed=42,
    )
    print(f"  Training samples: {len(dataloader.dataset)}")
    print()

    if len(dataloader.dataset) == 0:
        print("Error: no valid training samples found in data directory.", file=sys.stderr)
        monitor.close()
        return 1

    # Build pipeline and run
    pipeline = TrainingPipeline(training_config)

    resume_path = Path(args.resume) if args.resume else None

    try:
        pipeline.train(dataloader=dataloader, resume_from=resume_path)
    except Exception as e:
        print(f"Error during training: {e}", file=sys.stderr)
        monitor.close()
        return 1

    monitor.close()
    print("Training complete!")
    return 0


def main() -> None:
    """Entry point — parse args and run training."""
    args = parse_args()
    sys.exit(run_training(args))


if __name__ == "__main__":
    main()
