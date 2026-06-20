"""Unit tests for application entry points.

Tests argument parsing and importability without requiring pygame or full deps.
Covers: main.py, generate_data.py, train.py, evaluate.py
"""

import pytest


class TestMainImport:
    """Test that src.main can be imported without crashing."""

    def test_import_main_module(self):
        """Importing src.main should succeed (no side effects on import)."""
        import src.main

        assert hasattr(src.main, "parse_args")
        assert hasattr(src.main, "run_game")
        assert hasattr(src.main, "main")

    def test_parse_args_defaults(self):
        """Parsing with no arguments should return sensible defaults."""
        from src.main import parse_args

        args = parse_args([])
        assert args.model_path is None
        assert args.scale == 2
        assert args.ddim_steps == 15

    def test_parse_args_custom(self):
        """Parsing with explicit arguments should populate all fields."""
        from src.main import parse_args

        args = parse_args([
            "--model-path", "checkpoints/best",
            "--scale", "3",
            "--ddim-steps", "10",
        ])
        assert args.model_path == "checkpoints/best"
        assert args.scale == 3
        assert args.ddim_steps == 10

    def test_parse_args_invalid_scale(self):
        """Invalid scale factor should raise SystemExit."""
        from src.main import parse_args

        with pytest.raises(SystemExit):
            parse_args(["--scale", "5"])


class TestGenerateDataArgs:
    """Test generate_data.py argument parsing."""

    def test_import_generate_data_module(self):
        """Importing src.generate_data should succeed."""
        import src.generate_data

        assert hasattr(src.generate_data, "parse_args")
        assert hasattr(src.generate_data, "run_generation")
        assert hasattr(src.generate_data, "main")

    def test_parse_args_defaults(self):
        """Default arguments should be sensible."""
        from src.generate_data import parse_args

        args = parse_args([])
        assert args.output_dir == "data/training"
        assert args.sessions == 100
        assert args.policies == "random,heuristic"
        assert args.seed is None
        assert args.workers is None

    def test_parse_args_custom(self):
        """Custom arguments should be correctly parsed."""
        from src.generate_data import parse_args

        args = parse_args([
            "--output-dir", "/tmp/test_data",
            "--sessions", "50",
            "--policies", "random",
            "--seed", "42",
            "--workers", "4",
        ])
        assert args.output_dir == "/tmp/test_data"
        assert args.sessions == 50
        assert args.policies == "random"
        assert args.seed == 42
        assert args.workers == 4

    def test_parse_args_multiple_policies(self):
        """Multiple comma-separated policies should be a single string."""
        from src.generate_data import parse_args

        args = parse_args(["--policies", "random,heuristic,recorded"])
        assert args.policies == "random,heuristic,recorded"


class TestTrainArgs:
    """Test train.py argument parsing."""

    def test_import_train_module(self):
        """Importing src.train should succeed."""
        import src.train

        assert hasattr(src.train, "parse_args")
        assert hasattr(src.train, "run_training")
        assert hasattr(src.train, "main")

    def test_parse_args_defaults(self):
        """Default arguments should be sensible."""
        from src.train import parse_args

        args = parse_args([])
        assert args.config is None
        assert args.data_dir == "data/training"
        assert args.output_dir == "checkpoints"
        assert args.batch_size == 8
        assert args.lr == 1e-4
        assert args.max_steps == 500000
        assert args.resume is None
        assert args.log_dir == "runs/"

    def test_parse_args_custom(self):
        """Custom arguments should be correctly parsed."""
        from src.train import parse_args

        args = parse_args([
            "--config", "my_config.json",
            "--data-dir", "/data/custom",
            "--output-dir", "/tmp/checkpoints",
            "--batch-size", "16",
            "--lr", "3e-4",
            "--max-steps", "100000",
            "--resume", "checkpoints/step_50000",
            "--log-dir", "logs/experiment1",
        ])
        assert args.config == "my_config.json"
        assert args.data_dir == "/data/custom"
        assert args.output_dir == "/tmp/checkpoints"
        assert args.batch_size == 16
        assert args.lr == 3e-4
        assert args.max_steps == 100000
        assert args.resume == "checkpoints/step_50000"
        assert args.log_dir == "logs/experiment1"

    def test_parse_args_resume_only(self):
        """Resume flag can be set independently."""
        from src.train import parse_args

        args = parse_args(["--resume", "checkpoints/step_10000"])
        assert args.resume == "checkpoints/step_10000"
        # Other defaults preserved
        assert args.batch_size == 8
        assert args.max_steps == 500000


class TestEvaluateArgs:
    """Test evaluate.py argument parsing."""

    def test_import_evaluate_module(self):
        """Importing src.evaluate should succeed."""
        import src.evaluate

        assert hasattr(src.evaluate, "parse_args")
        assert hasattr(src.evaluate, "run_evaluation")
        assert hasattr(src.evaluate, "main")

    def test_parse_args_required_checkpoint(self):
        """--checkpoint is required; omitting it should raise SystemExit."""
        from src.evaluate import parse_args

        with pytest.raises(SystemExit):
            parse_args([])

    def test_parse_args_defaults(self):
        """Default arguments (with required checkpoint) should be sensible."""
        from src.evaluate import parse_args

        args = parse_args(["--checkpoint", "step_50000"])
        assert args.checkpoint == "step_50000"
        assert args.data_dir == "data/training"
        assert args.sessions_dir is None
        assert args.output_dir == "evaluations/"
        assert args.num_frames == 10000

    def test_parse_args_custom(self):
        """Custom arguments should be correctly parsed."""
        from src.evaluate import parse_args

        args = parse_args([
            "--checkpoint", "best_model",
            "--data-dir", "/data/real_frames",
            "--sessions-dir", "/data/sessions",
            "--output-dir", "/tmp/eval_output",
            "--num-frames", "5000",
        ])
        assert args.checkpoint == "best_model"
        assert args.data_dir == "/data/real_frames"
        assert args.sessions_dir == "/data/sessions"
        assert args.output_dir == "/tmp/eval_output"
        assert args.num_frames == 5000

    def test_parse_args_sessions_optional(self):
        """Sessions dir is optional and defaults to None."""
        from src.evaluate import parse_args

        args = parse_args(["--checkpoint", "ckpt_001"])
        assert args.sessions_dir is None
