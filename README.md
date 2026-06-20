# AI-Hallucinated Tetris

A neural network that generates every visual frame of a Tetris game in real-time — no game engine at runtime. The AI "hallucinates" what Tetris should look like based on your keyboard inputs and the last few frames it generated.

Inspired by [GameNGen](https://gamengen.github.io/) (DOOM) and [Oasis](https://oasis-model.github.io/) (Minecraft), this applies the same concept to a puzzle game for the first time.

## How It Works

1. **Data Generation**: A real Tetris engine generates millions of labeled (action, frame) pairs
2. **Training**: A conditional diffusion model (U-Net + cross-attention) learns to predict the next frame given 4 prior frames and a player action
3. **Inference**: At runtime, the model generates frames at ~5 FPS conditioned on your keyboard input — no game logic runs, just neural network inference

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# Generate training data (64x64 frames, ~5 seconds)
python -m src.generate_data --sessions 100 --seed 42 --output-dir data/training_64

# Train the model (~25 min on M3 Pro for 1000 steps)
python -m src.train --data-dir data/training_64 --max-steps 1000 --small-model --batch-size 8

# Play the hallucinated game
python -m src.main --model-path checkpoints/step_1000 --scale 4
```

## Controls

- Arrow keys: Move left/right, Rotate CW
- Z: Rotate CCW
- Space: Hard drop
- F3: Toggle debug overlay (FPS/latency)
- Escape: Quit (saves session)

## Architecture

- **Frame Generator**: U-Net with cross-attention for action conditioning
- **Sampling**: DDIM (5 steps for real-time on Apple Silicon)
- **Resolution**: 64×64 (chunky pixel art style)
- **Training data**: Deterministic Tetris renderer with random + heuristic policies

## Project Structure

```
src/
├── data_engine/     # Tetris simulator + renderer + dataset generator
├── model/           # U-Net, ActionEncoder, FrameGenerator, DDIM
├── training/        # Training loop, checkpointing, monitoring
├── inference/       # Real-time frame generation pipeline
├── display/         # pygame window, input handling, overlays
├── evaluation/      # FID, LPIPS, evaluation metrics
├── main.py          # Game entry point
├── train.py         # Training CLI
├── generate_data.py # Data generation CLI
└── evaluate.py      # Evaluation CLI
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- pygame 2.5+
- Apple Silicon (MPS) or NVIDIA GPU recommended

## Status

This is an early proof-of-concept. The model learns to generate frames that resemble Tetris after ~1000 training steps, but more training is needed for crisp, game-logic-consistent output.
