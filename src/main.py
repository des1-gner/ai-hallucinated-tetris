"""Main application entry point for AI-Hallucinated Tetris.

Wires together InferencePipeline, DisplayWindow, InputHandler,
OverlayRenderer, and SessionSerializer into a real-time game loop.

Usage:
    python -m src.main [--model-path PATH] [--scale 1-4] [--ddim-steps 10-20]

Requirements: 4.1, 5.1, 5.6, 6.1, 6.3-6.5
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    """Parse command-line arguments for the game application.

    Args:
        argv: Argument list (defaults to sys.argv[1:] if None).

    Returns:
        Parsed namespace with model_path, scale, and ddim_steps.
    """
    parser = argparse.ArgumentParser(
        description="AI-Hallucinated Tetris — real-time diffusion game"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to trained model checkpoint (omit for random-frame testing mode)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        choices=[1, 2, 3, 4],
        help="Window scale factor (default: 2)",
    )
    parser.add_argument(
        "--ddim-steps",
        type=int,
        default=5,
        help="Number of DDIM denoising steps (3-20, default: 5)",
    )
    return parser.parse_args(argv)


def run_game(args: argparse.Namespace) -> None:
    """Main game loop — initializes components and runs until quit.

    Args:
        args: Parsed CLI arguments.
    """
    try:
        import pygame  # noqa: F401
    except ImportError:
        print(
            "Error: pygame is required but not installed.\n"
            "Install it with: pip install pygame>=2.5",
            file=sys.stderr,
        )
        sys.exit(1)

    # Import game components (after pygame check)
    from src.data_models import DisplayConfig, InferenceConfig
    from src.display.input_handler import InputHandler
    from src.display.overlays import OverlayRenderer
    from src.display.window import DisplayWindow
    from src.evaluation.session_serializer import SessionSerializer
    from src.inference.pipeline import InferencePipeline

    # Build configuration
    model_path = Path(args.model_path) if args.model_path else None
    inference_config = InferenceConfig(ddim_steps=args.ddim_steps, latency_budget_ms=500.0)
    display_config = DisplayConfig(scale_factor=args.scale)

    # Initialize components
    pipeline = InferencePipeline(model_path, inference_config)
    window = DisplayWindow(display_config)
    input_handler = InputHandler()
    overlay = OverlayRenderer()
    serializer = SessionSerializer()

    target_fps = inference_config.target_fps
    frame_interval = 1.0 / target_fps

    # Start a new session
    session = pipeline.start_session()
    game_over_displayed = False

    print(f"Session started: {session.session_id}")
    print(f"Mode: {'model' if model_path else 'random-frame testing'}")
    print(f"Scale: {args.scale}x | DDIM steps: {args.ddim_steps}")
    print("Controls: Arrow keys, Z=rotate CCW, Space=drop, F3=debug, Esc=quit")

    try:
        while window.is_open:
            frame_start = time.time()

            # 1. Poll window events
            events = window.poll_events()

            # 2. Process input
            action = input_handler.poll_action(events)

            # 3. Check quit
            if input_handler.is_quit_requested:
                break

            # 4. Handle game-over state
            if pipeline.is_game_over():
                if not game_over_displayed:
                    game_over_displayed = True

                # Show game-over overlay
                frame = pipeline.get_current_frame()
                frame = overlay.render_game_over_prompt(frame)
                window.show_frame(frame)

                # Wait for restart or quit
                if input_handler.is_restart_requested:
                    # Save completed session
                    completed = pipeline.stop()
                    session_dir = Path("sessions") / completed.session_id
                    serializer.save(completed, session_dir)

                    # Start fresh session
                    session = pipeline.start_session()
                    game_over_displayed = False
                    print(f"New session started: {session.session_id}")

                # Sleep and continue without inference
                _sleep_remainder(frame_start, frame_interval)
                continue

            # 5. Submit action to inference pipeline
            pipeline.submit_action(action.name.lower())

            # 6. Run inference step
            inference_start = time.time()
            pipeline.run_inference_step()
            latency_ms = (time.time() - inference_start) * 1000.0

            # 7. Get current frame
            frame = pipeline.get_current_frame()

            # 8. Apply debug overlay if enabled
            if input_handler.debug_enabled:
                elapsed = time.time() - frame_start
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                frame = overlay.render_debug_overlay(frame, fps, latency_ms)

            # 9. Display frame
            window.show_frame(frame)

            # 10. Sleep to maintain target FPS
            _sleep_remainder(frame_start, frame_interval)

    finally:
        # Save session on exit
        completed = pipeline.stop()
        session_dir = Path("sessions") / completed.session_id
        serializer.save(completed, session_dir)
        print(f"Session saved: {session_dir}")

        # Close window
        window.close()


def _sleep_remainder(frame_start: float, frame_interval: float) -> None:
    """Sleep for the remaining time in the frame interval."""
    elapsed = time.time() - frame_start
    remaining = frame_interval - elapsed
    if remaining > 0:
        time.sleep(remaining)


def main() -> None:
    """Entry point — parse args and run game."""
    args = parse_args()
    run_game(args)


if __name__ == "__main__":
    main()
