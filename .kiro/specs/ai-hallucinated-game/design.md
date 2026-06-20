# Design Document: AI-Hallucinated Tetris Game

## Overview

This system replaces a traditional Tetris game engine with a conditional diffusion model that generates every visual frame of gameplay. The player interacts via keyboard, and a neural network produces the next frame conditioned on recent visual history and the player's action. A data generation pipeline creates millions of labeled training tuples from a deterministic Tetris simulator, and a training pipeline trains the U-Net diffusion model on this data. At runtime, a real-time inference loop feeds player inputs to the model and displays generated frames at 5 FPS in a native desktop window.

The core challenge is maintaining game-logic consistency (piece shapes, gravity, line clearing, scoring) purely through learned frame generation — no game state is tracked at runtime.

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Model architecture | U-Net with cross-attention | Proven in image generation; cross-attention enables clean action conditioning |
| Sampling strategy | DDIM (10-20 steps) | Deterministic, fast; enables 200ms inference budget |
| Training data format | PNG + JSON metadata | Lossless frames preserve pixel detail; JSON enables flexible metadata |
| Frame resolution | 256×256 RGB | Sufficient for Tetris visual detail; tractable for single-GPU training/inference |
| Runtime target | Single GPU (RTX 3080+, 10GB+ VRAM) | Accessible hardware; sufficient for real-time inference |
| Display framework | pygame | Lightweight, cross-platform, minimal latency for frame blitting |
| Data generation parallelism | Multiprocessing | Enables meeting 1M+ tuple target in reasonable time |

## Architecture

```mermaid
graph TD
    subgraph Training Phase
        DE[Data_Engine<br/>Tetris Simulator] -->|PNG + metadata| DS[Data Store<br/>Training Tuples]
        DS --> TP[Training_Pipeline]
        TP -->|Checkpoints| MS[Model Store]
    end

    subgraph Runtime Phase
        KB[Keyboard Input] --> DW[Display_Window<br/>pygame]
        DW -->|Action| IP[Inference_Pipeline]
        IP -->|Encoded Action| AE[Action_Encoder]
        AE -->|Embedding| FG[Frame_Generator<br/>U-Net]
        IP -->|Frame Buffer| FG
        FG -->|Generated Frame| IP
        IP -->|Frame| DW
        MS -->|Trained Weights| FG
    end

    subgraph Evaluation
        IP -->|Session Recording| SR[Session Store<br/>JSON + PNGs]
        SR --> EV[Evaluation Pipeline]
        EV -->|Metrics Report| MR[Metrics JSON]
    end
```

### Component Interaction Flow (Runtime)

```mermaid
sequenceDiagram
    participant Player
    participant Display_Window
    participant Inference_Pipeline
    participant Action_Encoder
    participant Frame_Generator

    Player->>Display_Window: Key press (e.g., left arrow)
    Display_Window->>Inference_Pipeline: action = move_left
    Inference_Pipeline->>Action_Encoder: encode(move_left)
    Action_Encoder-->>Inference_Pipeline: embedding vector
    Inference_Pipeline->>Frame_Generator: generate(frame_buffer, embedding)
    Frame_Generator-->>Inference_Pipeline: new 256x256 RGB frame
    Inference_Pipeline->>Inference_Pipeline: update Frame_Buffer
    Inference_Pipeline->>Display_Window: display frame
    Display_Window->>Player: rendered frame (upscaled)
```

## Components and Interfaces

### 1. Data_Engine

**Responsibility:** Simulate Tetris gameplay and produce labeled training tuples.

```python
class DataEngine:
    """Deterministic Tetris simulator for training data generation."""

    def __init__(self, config: DataEngineConfig) -> None: ...

    def reset(self) -> GameState:
        """Reset board to empty state, spawn first piece, return initial state."""
        ...

    def step(self, action: Action) -> Tuple[GameState, np.ndarray, bool]:
        """Advance one simulation step.
        
        Args:
            action: The player action for this step.
            
        Returns:
            (new_game_state, rendered_frame_256x256x3_uint8, is_game_over)
        """
        ...

    def render(self, state: GameState) -> np.ndarray:
        """Render a game state to a 256x256 RGB numpy array (deterministic)."""
        ...

    def generate_dataset(self, output_dir: Path, num_sessions: int, policy: str) -> DatasetManifest:
        """Generate a full dataset of training tuples.
        
        Args:
            output_dir: Directory to write PNG frames and metadata.
            num_sessions: Number of game sessions to simulate.
            policy: One of 'random', 'heuristic', 'recorded'.
            
        Returns:
            Manifest listing all generated files and statistics.
        """
        ...
```

```python
@dataclass
class DataEngineConfig:
    board_width: int = 10
    board_height: int = 20
    frame_size: int = 256
    steps_per_second: int = 10
    line_clear_animation_frames: int = 3
    policies: List[str] = field(default_factory=lambda: ["random", "heuristic"])
    output_dir: Path = Path("data/training")
```

### 2. Frame_Generator (U-Net Diffusion Model)

**Responsibility:** Generate next game frame conditioned on temporal context and player action.

```python
class FrameGenerator(nn.Module):
    """Conditional U-Net diffusion model for frame generation."""

    def __init__(self, config: ModelConfig) -> None: ...

    def forward(
        self,
        noisy_frame: torch.Tensor,       # (B, 3, 256, 256) - noised target
        timestep: torch.Tensor,           # (B,) - diffusion timestep
        context_frames: torch.Tensor,     # (B, 12, 256, 256) - 4 frames concat
        action_embedding: torch.Tensor,   # (B, embed_dim) - encoded action
    ) -> torch.Tensor:
        """Predict noise for denoising step.
        
        Returns:
            Predicted noise tensor (B, 3, 256, 256).
        """
        ...

    def generate(
        self,
        context_frames: torch.Tensor,
        action_embedding: torch.Tensor,
        num_steps: int = 15,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate a single frame using DDIM sampling.
        
        Returns:
            Generated frame (B, 3, 256, 256), values in [0, 1].
        """
        ...
```

```python
@dataclass
class ModelConfig:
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
```

### 3. Action_Encoder

**Responsibility:** Map discrete player actions to learned embedding vectors.

```python
class ActionEncoder(nn.Module):
    """Learned embedding for discrete player actions."""

    ACTIONS: ClassVar[List[str]] = [
        "move_left", "move_right", "rotate_clockwise",
        "rotate_counterclockwise", "hard_drop", "no_op"
    ]

    def __init__(self, embed_dim: int = 64) -> None: ...

    def forward(self, action_id: torch.Tensor) -> torch.Tensor:
        """Encode action index to embedding vector.
        
        Args:
            action_id: (B,) tensor of action indices [0..5].
            
        Returns:
            (B, embed_dim) embedding vector.
        """
        ...

    @classmethod
    def action_to_id(cls, action_name: str) -> int:
        """Convert action name string to integer ID. Raises ValueError for unknown actions."""
        ...
```

### 4. Training_Pipeline

**Responsibility:** Train Frame_Generator on synthetic data with diffusion objective.

```python
class TrainingPipeline:
    """Handles training loop, checkpointing, and evaluation."""

    def __init__(self, config: TrainingConfig) -> None: ...

    def train(self, resume_from: Optional[Path] = None) -> None:
        """Run training loop. Resumes from checkpoint if path given."""
        ...

    def save_checkpoint(self, step: int) -> Path:
        """Save model, optimizer, scheduler, and step count."""
        ...

    def load_checkpoint(self, path: Path) -> int:
        """Restore full training state. Returns the step count."""
        ...

    def evaluate(self, num_sessions: int = 50) -> EvaluationReport:
        """Run evaluation metrics (FID, LPIPS, piece-identity, line-clear accuracy)."""
        ...
```

```python
@dataclass
class TrainingConfig:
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
```

### 5. Inference_Pipeline

**Responsibility:** Real-time frame generation loop with action queuing and latency management.

```python
class InferencePipeline:
    """Manages real-time frame generation from player actions."""

    def __init__(self, model_path: Path, config: InferenceConfig) -> None: ...

    def start_session(self) -> GameSession:
        """Initialize Frame_Buffer with 4 empty-board frames and begin loop."""
        ...

    def submit_action(self, action: str) -> None:
        """Queue a player action for the next generation cycle.
        Only the most recent queued action is retained.
        """
        ...

    def get_current_frame(self) -> np.ndarray:
        """Return the latest displayable frame (256x256 RGB uint8)."""
        ...

    def is_game_over(self) -> bool:
        """Check if game-over has been detected (10 consecutive high-confidence frames)."""
        ...

    def stop(self) -> GameSession:
        """Stop inference loop and return the recorded session."""
        ...
```

```python
@dataclass
class InferenceConfig:
    ddim_steps: int = 15
    guidance_scale: float = 3.0
    target_fps: float = 5.0
    latency_budget_ms: float = 200.0
    game_over_confidence_threshold: float = 0.8
    game_over_consecutive_frames: int = 10
    model_path: Path = Path("checkpoints/best")
    device: str = "cuda"
```

### 6. Display_Window

**Responsibility:** Render frames, capture keyboard input, manage UI overlays.

```python
class DisplayWindow:
    """Native desktop window for game display and input capture."""

    def __init__(self, config: DisplayConfig) -> None: ...

    def show_frame(self, frame: np.ndarray) -> None:
        """Display a 256x256 RGB frame with current upscale factor."""
        ...

    def poll_action(self) -> str:
        """Return the current action based on keyboard state. Returns 'no_op' if no key."""
        ...

    def show_restart_prompt(self) -> None:
        """Overlay game-over / restart prompt on current frame."""
        ...

    def show_debug_overlay(self, fps: float, latency_ms: float) -> None:
        """Render FPS and latency info when debug mode is active."""
        ...

    def close(self) -> None:
        """Shut down the display window and free resources."""
        ...
```

```python
@dataclass
class DisplayConfig:
    scale_factor: int = 2  # 1x, 2x, 3x, or 4x
    window_title: str = "AI Tetris"
    target_fps: float = 5.0
```

### 7. Game Session Serializer

**Responsibility:** Serialize/deserialize game sessions for replay and analysis.

```python
class SessionSerializer:
    """Handles Game_Session persistence in JSON + PNG format."""

    def save(self, session: GameSession, output_dir: Path) -> Path:
        """Serialize session to JSON file with associated frame PNGs.
        
        Returns:
            Path to the saved JSON file.
        """
        ...

    def load(self, session_path: Path) -> GameSession:
        """Deserialize a Game_Session from JSON file.
        
        Raises:
            SessionValidationError: If JSON fails schema validation.
        """
        ...

    def validate_schema(self, data: dict) -> List[str]:
        """Validate session JSON against schema. Returns list of errors (empty = valid)."""
        ...
```

### 8. Evaluation Pipeline

**Responsibility:** Compute visual consistency metrics on recorded sessions.

```python
class EvaluationPipeline:
    """Computes FID, LPIPS, piece-identity, and line-clear metrics."""

    def __init__(self, data_engine: DataEngine, config: EvalConfig) -> None: ...

    def compute_fid(self, generated_frames: List[np.ndarray], real_frames: List[np.ndarray]) -> float:
        """Compute FID between generated and real frame distributions."""
        ...

    def compute_lpips(self, frame_sequences: List[List[np.ndarray]]) -> float:
        """Compute average LPIPS between consecutive frames across sessions."""
        ...

    def compute_piece_identity(self, sessions: List[GameSession]) -> float:
        """Measure piece-shape preservation across non-rotation frames."""
        ...

    def compute_line_clear_accuracy(self, sessions: List[GameSession]) -> float:
        """Compare line-clear events in generated vs ground-truth replays."""
        ...

    def generate_report(self, checkpoint_id: str) -> EvaluationReport:
        """Run all metrics and produce structured report."""
        ...
```

## Data Models

### Core Data Structures

```python
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional
from pathlib import Path
import numpy as np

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
    frame_path: Path        # relative path to PNG file
    game_state: GameState   # for metadata/evaluation only
    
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
    timestamps: List[str]   # ISO 8601 strings
    frame_paths: List[Path] # relative paths to PNG files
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
```

### Session JSON Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["session_id", "actions", "timestamps", "frame_paths", "random_seed", "initial_frame_buffer"],
  "properties": {
    "session_id": { "type": "string", "format": "uuid" },
    "actions": {
      "type": "array",
      "items": { "type": "integer", "minimum": 0, "maximum": 5 }
    },
    "timestamps": {
      "type": "array",
      "items": { "type": "string", "format": "date-time" }
    },
    "frame_paths": {
      "type": "array",
      "items": { "type": "string" }
    },
    "random_seed": { "type": "integer" },
    "initial_frame_buffer": {
      "type": "array",
      "items": { "type": "string" },
      "minItems": 4,
      "maxItems": 4
    }
  },
  "additionalProperties": false
}
```

### Training Tuple Metadata Schema

```json
{
  "session_id": "string (UUID)",
  "step_index": "integer",
  "action": "integer (0-5)",
  "board_state": "array[20][10] of int (0-7)",
  "active_piece": "integer (0-6)",
  "next_piece": "integer (0-6)",
  "score": "integer",
  "level": "integer",
  "lines_cleared": "integer"
}
```

### File System Layout

```
project/
├── data/
│   └── training/
│       ├── manifest.json
│       ├── session_0001/
│       │   ├── frames/
│       │   │   ├── 000000.png
│       │   │   ├── 000001.png
│       │   │   └── ...
│       │   └── metadata.jsonl   (one JSON object per line per tuple)
│       └── session_0002/
│           └── ...
├── checkpoints/
│   ├── step_010000/
│   │   ├── model.pt
│   │   ├── optimizer.pt
│   │   ├── scheduler.pt
│   │   └── meta.json          (step count, config)
│   └── best/
├── sessions/
│   └── session_<uuid>/
│       ├── session.json
│       └── frames/
│           ├── 000000.png
│           └── ...
├── evaluations/
│   └── eval_<checkpoint_id>.json
└── src/
    ├── data_engine/
    ├── model/
    ├── training/
    ├── inference/
    ├── display/
    └── evaluation/
```



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Board Invariants Preserved After Every Step

*For any* sequence of valid actions applied to the Data_Engine, after each step the board SHALL have dimensions exactly 20 rows × 10 columns, all cell values SHALL be in [0, 7], and the active piece type SHALL be one of the 7 standard tetrominoes.

**Validates: Requirements 1.1**

### Property 2: Simulation Step Produces Complete Training Tuple

*For any* valid action and any reachable game state, calling `step()` on the Data_Engine SHALL return a tuple containing a valid Action enum value, a GameState with all fields populated, and an RGB frame of shape (256, 256, 3) with dtype uint8.

**Validates: Requirements 1.2**

### Property 3: Deterministic Rendering

*For any* valid GameState, rendering it multiple times SHALL produce pixel-identical frames (i.e., `render(state) == render(state)` byte-for-byte).

**Validates: Requirements 1.5**

### Property 4: Line-Clear Animation Frame Count

*For any* board configuration and action that triggers a line clear, the Data_Engine SHALL produce exactly 3 intermediate animation frames before yielding the collapsed board state frame.

**Validates: Requirements 1.6**

### Property 5: Game-Over Triggers Reset to Empty Board

*For any* game state where `is_game_over` becomes true, the next state produced by the Data_Engine SHALL have an empty board (all cells 0), a new active piece, score reset to 0, and a new session identifier.

**Validates: Requirements 1.8**

### Property 6: Valid Model Input Produces Valid Output

*For any* context tensor of shape (B, 12, 256, 256) with values in [0, 1], any action embedding of shape (B, 64), and any guidance scale in [1.0, 10.0], the Frame_Generator `generate()` method SHALL return a tensor of shape (B, 3, 256, 256) with all values in [0, 1].

**Validates: Requirements 2.1, 2.2, 2.5**

### Property 7: Invalid Model Input Rejection

*For any* context tensor with fewer than 4 concatenated frames (channel dim < 12) or any action ID outside the range [0, 5], the Frame_Generator SHALL raise an error specifying the invalid parameter rather than producing output.

**Validates: Requirements 2.7**

### Property 8: Action Encoder Produces Correct Embeddings

*For any* action ID in [0, 5], the Action_Encoder SHALL produce a non-zero embedding vector of shape (embed_dim,). The mapping SHALL be deterministic — the same action ID always produces the same embedding.

**Validates: Requirements 2.6**

### Property 9: Checkpoint Resume Equivalence

*For any* training run interrupted at step N and resumed from the step-N checkpoint, the optimizer state, learning rate, and step counter SHALL be identical to the values at step N, and the next training step SHALL produce equivalent parameter updates to uninterrupted training (within floating-point tolerance).

**Validates: Requirements 3.5**

### Property 10: Gradient Accumulation Equivalence

*For any* mini-batch sequence of K batches each of size B, accumulating gradients over K steps SHALL produce aggregate gradients equivalent (within FP16 tolerance) to a single forward-backward pass on a batch of size K×B.

**Validates: Requirements 3.6**

### Property 11: Divergence Detection

*For any* sequence of training loss values where the current loss exceeds 10× the moving average of the preceding 1,000 steps, the Training_Pipeline SHALL halt and log a divergence warning within 1 step of the spike.

**Validates: Requirements 3.7**

### Property 12: Frame Buffer Size Invariant

*For any* sequence of N successfully generated frames (N ≥ 4), the Frame_Buffer SHALL contain exactly 4 frames, and those frames SHALL be the 4 most recently generated frames in order. The buffer SHALL NOT be updated when inference times out and a repeated frame is displayed.

**Validates: Requirements 4.1, 4.7**

### Property 13: Action Queue Retains Only Most Recent

*For any* sequence of actions submitted while the Frame_Generator is processing, the Inference_Pipeline SHALL retain only the chronologically last action and discard all prior queued actions.

**Validates: Requirements 4.6**

### Property 14: Key-to-Action Mapping

*For any* sequence of keyboard events within a single frame interval, the resulting action SHALL correspond to the mapped action of the chronologically last key-down event for a mapped key. If no mapped key was pressed, the result SHALL be no_op.

**Validates: Requirements 5.2, 5.4**

### Property 15: Game-Over Detection Threshold

*For any* sequence of frame classifier confidence values, game-over SHALL be detected if and only if there exist 10 consecutive values each exceeding 0.8. Fewer than 10 consecutive high-confidence frames SHALL NOT trigger game-over.

**Validates: Requirements 6.3**

### Property 16: Session Recording Completeness

*For any* Game_Session with N player actions processed, the recorded session SHALL contain exactly N action entries, N timestamps, and N frame paths, all in chronological order.

**Validates: Requirements 7.1**

### Property 17: Session Serialization Round-Trip

*For any* valid GameSession object, serializing to JSON and then deserializing SHALL produce a GameSession with identical action sequences, timestamps, frame path lists, random seed, and initial frame buffer paths.

**Validates: Requirements 8.3**

### Property 18: PNG Lossless Round-Trip

*For any* 256×256 RGB frame (uint8 values), saving to PNG format and reloading SHALL produce a pixel-identical frame (byte-for-byte equality).

**Validates: Requirements 8.4**

### Property 19: Invalid Session JSON Rejection

*For any* JSON document that violates the Game_Session schema (missing required fields, wrong types, out-of-range values, or extra fields), the SessionSerializer SHALL reject the document with a specific validation error message and SHALL NOT crash or return a partial session.

**Validates: Requirements 8.5**

### Property 20: Replay Determinism

*For any* serialized Game_Session, replaying the session using the stored action sequence, initial Frame_Buffer, and random seed SHALL produce frame outputs identical to the original recorded frames (pixel-exact).

**Validates: Requirements 8.2**

## Error Handling

### Data_Engine Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| Write failure during data generation | Log session_id + tuple_index, skip failed tuple, continue | 1.9 |
| Invalid policy configuration | Raise `ConfigurationError` at startup with supported policies | 1.3 |
| Board overflow (invalid state) | Trigger game-over, record final frame, reset | 1.8 |

### Frame_Generator Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| Context frames < 4 | Reject with `InvalidInputError("Expected 4 context frames, got N")` | 2.7 |
| Unrecognized action ID | Reject with `InvalidInputError("Unknown action ID: X")` | 2.7 |
| GPU out-of-memory | Reduce DDIM steps to minimum (10), retry once; if still OOM, halt with error | 2.4 |
| NaN in model output | Log warning, return last valid frame, do not update Frame_Buffer | 2.2 |

### Training_Pipeline Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| Loss divergence (>10× moving avg) | Halt training, log step count + loss value | 3.7 |
| Checkpoint write failure | Retry once; if still failing, halt with error (don't lose progress) | 3.3 |
| Invalid checkpoint on resume | Raise `CheckpointError` with specific corruption detail | 3.5 |
| Mixed-precision overflow | GradScaler handles via dynamic loss scaling; log if scale drops below threshold | 3.2 |

### Inference_Pipeline Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| Inference exceeds 200ms | Display last frame (repeated), continue pending generation, don't update buffer | 4.5, 4.7 |
| Action received during inference | Queue action (keep only most recent), process after current completes | 4.6 |
| Model fails to load | Raise `ModelLoadError` with path and reason; prevent session start | 4.1 |
| Game-over classifier unavailable | Log warning, disable auto-detection, require manual restart | 6.3 |

### Session Serialization Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| JSON schema validation failure | Raise `SessionValidationError` listing specific schema violations | 8.5 |
| Referenced frame file missing | Raise `SessionValidationError("Frame not found: path")` | 8.1 |
| Disk full during session save | Attempt to save JSON (small), warn about incomplete frame saves | 5.6 |

### Display_Window Errors

| Error Condition | Handling Strategy | Requirement |
|----------------|-------------------|-------------|
| Display initialization failure | Fall back to 1x scale; if still failing, exit with error | 5.1 |
| Escape pressed — save timeout | Force-close after 2 seconds even if save incomplete, log warning | 5.6 |

## Testing Strategy

### Dual Testing Approach

This project uses both **property-based tests** and **example-based unit tests** for comprehensive coverage:

- **Property-based tests** verify universal correctness guarantees across large random input spaces (100+ iterations each)
- **Unit tests** cover specific examples, edge cases, integration points, and behaviors not amenable to PBT

### Property-Based Testing

**Library:** [Hypothesis](https://hypothesis.readthedocs.io/) (Python)

**Configuration:**
- Minimum 100 examples per property test
- Deadline: None (some tests involve model inference)
- Database: store failing examples for regression
- Profile: `ci` with 200 examples for CI runs

**Property Test Tag Format:**
```python
# Feature: ai-hallucinated-game, Property N: <property text>
```

**Properties to implement (referencing Correctness Properties above):**

| Property | Component Under Test | Key Generator Strategy |
|----------|---------------------|----------------------|
| 1: Board invariants | DataEngine.step() | Random action sequences (1-1000 steps) |
| 2: Step completeness | DataEngine.step() | Random valid actions + reachable states |
| 3: Deterministic rendering | DataEngine.render() | Random valid GameState objects |
| 4: Line-clear frames | DataEngine.step() | Board states with full rows + completing action |
| 5: Game-over reset | DataEngine | Action sequences that fill the board |
| 6: Valid model I/O | FrameGenerator.generate() | Random tensors of correct shape, random guidance scales |
| 7: Invalid input rejection | FrameGenerator | Wrong tensor shapes, invalid action IDs |
| 8: Action encoder | ActionEncoder.forward() | Action IDs [0-5] |
| 9: Checkpoint equivalence | TrainingPipeline | Small model + short training runs with fixed seeds |
| 10: Gradient accumulation | TrainingPipeline | Random input batches, compare accumulated vs full |
| 11: Divergence detection | TrainingPipeline | Synthetic loss sequences with spikes |
| 12: Frame buffer invariant | InferencePipeline | Random frame sequences, simulated timeouts |
| 13: Action queue | InferencePipeline | Rapid action submissions during mock inference |
| 14: Key-to-action | DisplayWindow | Random key event sequences within intervals |
| 15: Game-over detection | InferencePipeline | Sequences of confidence values (0.0-1.0) |
| 16: Recording completeness | InferencePipeline | Variable-length action sequences |
| 17: Session round-trip | SessionSerializer | Random valid GameSession objects |
| 18: PNG round-trip | Frame I/O | Random uint8 arrays of shape (256, 256, 3) |
| 19: Invalid JSON rejection | SessionSerializer | Mutated/corrupted JSON documents |
| 20: Replay determinism | InferencePipeline + FrameGenerator | Recorded sessions with fixed seeds |

### Unit Tests (Example-Based)

| Area | Tests | Coverage |
|------|-------|----------|
| DataEngine policies | Each policy type produces valid tuples | Req 1.3 |
| DataEngine timing | Steps advance at 10/s simulated time | Req 1.7 |
| U-Net architecture | Cross-attention layers present and connected | Req 2.3 |
| Training FP16 | Training step completes in mixed precision | Req 3.2 |
| Checkpoint files | Required files exist after checkpoint interval | Req 3.3 |
| Metric logging | TensorBoard events logged at interval | Req 3.4 |
| DDIM steps | Sampler executes correct step count | Req 4.4 |
| Timeout handling | Repeated frame displayed on slow inference | Req 4.5 |
| Display scaling | Window size = 256 × scale_factor | Req 5.1 |
| Debug overlay toggle | F3 toggles overlay on/off | Req 5.5 |
| Escape shutdown | Session saved, window closed <2s | Req 5.6 |
| Session start | Frame buffer initialized with 4 empty frames | Req 6.1 |
| Restart prompt | Enter resets, Escape closes | Req 6.4, 6.5 |
| Prompt holds frame | No new frames generated during prompt | Req 6.6 |

### Integration Tests

| Area | Tests | Coverage |
|------|-------|----------|
| Data generation at scale | Generate 10K tuples, verify counts and distribution | Req 1.4 |
| End-to-end training | Train for 100 steps, verify loss decreases | Req 3.1 |
| FID computation | Compute FID on small test set, verify valid score | Req 7.2 |
| LPIPS computation | Compute over small session set | Req 7.3 |
| Piece-identity classifier | Train small classifier, verify >95% on validation | Req 7.4 |
| Line-clear accuracy | Compare small session vs Data_Engine replay | Req 7.5 |
| Evaluation report | Run eval, verify all fields present | Req 7.6 |
| Inference latency | Benchmark on target GPU, verify <200ms | Req 2.4, 4.2 |
| Game-over FID | Verify game-over frames within 1.5× threshold | Req 6.2 |

### Test Organization

```
tests/
├── properties/
│   ├── test_data_engine_props.py    # Properties 1-5
│   ├── test_model_props.py          # Properties 6-8
│   ├── test_training_props.py       # Properties 9-11
│   ├── test_inference_props.py      # Properties 12-13, 15-16, 20
│   ├── test_display_props.py        # Property 14
│   └── test_serialization_props.py  # Properties 17-19
├── unit/
│   ├── test_data_engine.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_inference.py
│   ├── test_display.py
│   └── test_session.py
└── integration/
    ├── test_data_generation.py
    ├── test_training_e2e.py
    ├── test_evaluation.py
    └── test_inference_latency.py
```

### CI Configuration

- **Unit + property tests**: Run on every commit (~5 min)
- **Integration tests**: Run nightly or on PR to main (~30 min, requires GPU)
- **Full evaluation**: Run weekly or on model checkpoint promotion
