"""Core data models and enums for the AI-Hallucinated Tetris system."""

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# --- Enums ---


class Action(IntEnum):
    """Discrete player actions."""

    MOVE_LEFT = 0
    MOVE_RIGHT = 1
    ROTATE_CW = 2
    ROTATE_CCW = 3
    HARD_DROP = 4
    NO_OP = 5


class PieceType(IntEnum):
    """Standard Tetris tetrominoes."""

    I = 0
    O = 1
    T = 2
    S = 3
    Z = 4
    J = 5
    L = 6


# --- Core Data Structures ---


@dataclass
class GameState:
    """Internal state of the Tetris board (Data_Engine only — not used at runtime)."""

    board: np.ndarray  # (20, 10) int8 — 0 = empty, 1-7 = piece types
    active_piece: PieceType
    active_position: Tuple[int, int]  # (row, col) of piece origin
    active_rotation: int  # 0-3
    next_piece: PieceType
    score: int
    level: int
    lines_cleared: int
    is_game_over: bool


@dataclass
class TrainingTuple:
    """A single training data point."""

    session_id: str
    step_index: int
    action: Action
    frame_path: Path  # relative path to PNG file
    game_state: GameState  # for metadata/evaluation only


@dataclass
class DatasetManifest:
    """Summary of a generated dataset."""

    total_tuples: int
    total_sessions: int
    policies_used: List[str]
    output_dir: Path
    frames_per_policy: Dict[str, int]


@dataclass
class GameSession:
    """A recorded sequence of actions and frames."""

    session_id: str
    actions: List[Action]
    timestamps: List[str]  # ISO 8601 strings
    frame_paths: List[Path]  # relative paths to PNG files
    random_seed: int
    initial_frame_buffer: List[Path]  # 4 initial frames


@dataclass
class EvaluationReport:
    """Structured metrics report."""

    checkpoint_id: str
    fid_score: float
    lpips_mean: float
    piece_identity_accuracy: float
    line_clear_accuracy: float
    num_sessions_evaluated: int
    num_frames_evaluated: int
    game_over_fid_score: Optional[float] = None


# --- Configuration Dataclasses ---


@dataclass
class DataEngineConfig:
    """Configuration for the Data_Engine (Tetris simulator)."""

    board_width: int = 10
    board_height: int = 20
    frame_size: int = 256
    steps_per_second: int = 10
    line_clear_animation_frames: int = 3
    policies: List[str] = field(default_factory=lambda: ["random", "heuristic"])
    output_dir: Path = Path("data/training")


@dataclass
class ModelConfig:
    """Configuration for the Frame_Generator U-Net model."""

    image_size: int = 256
    in_channels: int = 3
    context_channels: int = 12  # 4 frames * 3 channels
    model_channels: int = 128
    channel_mult: Tuple[int, ...] = (1, 2, 4, 8)
    num_res_blocks: int = 2
    attention_resolutions: Tuple[int, ...] = (32, 16, 8)
    action_embed_dim: int = 64
    num_actions: int = 6
    dropout: float = 0.0
    use_fp16: bool = True


@dataclass
class TrainingConfig:
    """Configuration for the Training_Pipeline."""

    model: ModelConfig = field(default_factory=ModelConfig)
    batch_size: int = 8
    gradient_accumulation_steps: int = 8  # effective batch = 64
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 1000
    max_train_steps: int = 500_000
    checkpoint_interval: int = 10_000
    log_interval: int = 1_000
    validation_set_size: int = 5_000
    mixed_precision: bool = True
    output_dir: Path = Path("checkpoints")
    data_dir: Path = Path("data/training")
    divergence_threshold_factor: float = 10.0


@dataclass
class InferenceConfig:
    """Configuration for the Inference_Pipeline."""

    ddim_steps: int = 15
    guidance_scale: float = 3.0
    target_fps: float = 5.0
    latency_budget_ms: float = 200.0
    game_over_confidence_threshold: float = 0.8
    game_over_consecutive_frames: int = 10
    model_path: Path = Path("checkpoints/best")
    device: str = "cuda"


@dataclass
class DisplayConfig:
    """Configuration for the Display_Window (pygame UI)."""

    scale_factor: int = 2  # 1x, 2x, 3x, or 4x
    window_title: str = "AI Tetris"
    target_fps: float = 5.0


@dataclass
class EvalConfig:
    """Configuration for the Evaluation_Pipeline."""

    min_test_frames: int = 10_000
    min_sessions: int = 50
    min_frames_per_session: int = 500
    piece_classifier_accuracy_threshold: float = 0.95


# --- Session JSON Schema ---

SESSION_JSON_SCHEMA: Dict = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": [
        "session_id",
        "actions",
        "timestamps",
        "frame_paths",
        "random_seed",
        "initial_frame_buffer",
    ],
    "properties": {
        "session_id": {"type": "string", "format": "uuid"},
        "actions": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 5},
        },
        "timestamps": {
            "type": "array",
            "items": {"type": "string", "format": "date-time"},
        },
        "frame_paths": {
            "type": "array",
            "items": {"type": "string"},
        },
        "random_seed": {"type": "integer"},
        "initial_frame_buffer": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 4,
            "maxItems": 4,
        },
    },
    "additionalProperties": False,
}
