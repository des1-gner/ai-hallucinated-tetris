# Implementation Plan: AI-Hallucinated Tetris Game

## Overview

This plan implements the AI-hallucinated Tetris system in dependency order: core data structures first, then the Data_Engine simulator, the U-Net diffusion model, training pipeline, inference pipeline, display window, session serialization, and finally the evaluation pipeline. Each task builds on prior work and ends with integration wiring.

## Tasks

- [x] 1. Set up project structure and core data models
  - [x] 1.1 Create project directory structure and configuration files
    - Create the `src/` package with sub-packages: `data_engine/`, `model/`, `training/`, `inference/`, `display/`, `evaluation/`
    - Create `tests/` directory with sub-directories: `properties/`, `unit/`, `integration/`
    - Add `pyproject.toml` with dependencies: torch, pygame, hypothesis, pytest, numpy, Pillow, torchvision, tensorboard, scipy, lpips
    - Add `conftest.py` with Hypothesis profiles (default: 100 examples, ci: 200 examples)
    - _Requirements: All_

  - [x] 1.2 Implement core data models and enums
    - Create `src/data_models.py` with `Action(IntEnum)`, `PieceType(IntEnum)`, `GameState`, `TrainingTuple`, `DatasetManifest`, `GameSession`, `EvaluationReport` dataclasses
    - Implement the Session JSON schema as a Python dict for validation
    - Define all config dataclasses: `DataEngineConfig`, `ModelConfig`, `TrainingConfig`, `InferenceConfig`, `DisplayConfig`, `EvalConfig`
    - _Requirements: 1.1, 1.2, 2.6, 8.1_

- [x] 2. Implement Data_Engine (Tetris simulator and data generation)
  - [x] 2.1 Implement the Tetris board logic and piece mechanics
    - Create `src/data_engine/tetris_sim.py` with board initialization (20×10), piece spawning, gravity, collision detection, rotation (wall kicks), and line clearing
    - Implement all 7 tetromino shapes with their rotation states
    - Implement `reset()` returning initial `GameState` and `step(action)` returning `(GameState, frame, is_game_over)`
    - Handle game-over detection when a new piece cannot spawn
    - _Requirements: 1.1, 1.7, 1.8_

  - [ ]* 2.2 Write property tests for board invariants (Property 1)
    - **Property 1: Board Invariants Preserved After Every Step**
    - Generate random action sequences (1-1000 steps), verify board is always 20×10 with cell values in [0,7] and active piece in [0,6]
    - **Validates: Requirements 1.1**

  - [ ]* 2.3 Write property tests for step completeness (Property 2)
    - **Property 2: Simulation Step Produces Complete Training Tuple**
    - For random valid actions and reachable states, verify step() returns valid Action, fully-populated GameState, and frame of shape (256,256,3) uint8
    - **Validates: Requirements 1.2**

  - [x] 2.4 Implement deterministic frame rendering
    - Create `src/data_engine/renderer.py` with `render(state: GameState) -> np.ndarray`
    - Render grid background, colored tetrominoes (fixed color per piece type), next-piece preview, score display, and level indicator
    - Output 256×256 RGB uint8 numpy array
    - Ensure identical states produce pixel-identical outputs (no random elements, no anti-aliasing)
    - _Requirements: 1.5_

  - [ ]* 2.5 Write property tests for deterministic rendering (Property 3)
    - **Property 3: Deterministic Rendering**
    - Generate random valid GameState objects, render each twice, verify byte-for-byte equality
    - **Validates: Requirements 1.5**

  - [x] 2.6 Implement line-clear animation frames
    - Extend `step()` to produce 3 intermediate animation frames when lines are cleared before yielding the collapsed board frame
    - Implement flash/fade visual effect across the 3 frames for cleared rows
    - _Requirements: 1.6_

  - [ ]* 2.7 Write property tests for line-clear animation (Property 4)
    - **Property 4: Line-Clear Animation Frame Count**
    - Generate board states with full rows, apply completing action, verify exactly 3 animation frames are produced before collapse
    - **Validates: Requirements 1.6**

  - [ ]* 2.8 Write property tests for game-over reset (Property 5)
    - **Property 5: Game-Over Triggers Reset to Empty Board**
    - Generate action sequences that fill the board, verify next state after game-over has empty board, new piece, score=0, and new session ID
    - **Validates: Requirements 1.8**

  - [x] 2.9 Implement dataset generation with gameplay policies
    - Create `src/data_engine/generator.py` with `generate_dataset()` supporting random, heuristic, and recorded policies
    - Implement multiprocessing for parallel session generation
    - Write tuples as PNG frames + JSONL metadata per session
    - Generate `DatasetManifest` tracking total tuples, sessions, and policy distribution
    - Handle write failures: log session_id + tuple_index, skip, continue
    - _Requirements: 1.2, 1.3, 1.4, 1.9_

- [x] 3. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Implement Frame_Generator (U-Net diffusion model)
  - [x] 4.1 Implement Action_Encoder module
    - Create `src/model/action_encoder.py` with `ActionEncoder(nn.Module)`
    - Implement learned embedding table mapping 6 action IDs to `embed_dim`-dimensional vectors
    - Implement `action_to_id()` class method with ValueError for unknown actions
    - _Requirements: 2.6_

  - [ ]* 4.2 Write property tests for Action_Encoder (Property 8)
    - **Property 8: Action Encoder Produces Correct Embeddings**
    - For all action IDs [0-5], verify non-zero embedding of shape (embed_dim,) and deterministic mapping
    - **Validates: Requirements 2.6**

  - [x] 4.3 Implement U-Net backbone with cross-attention
    - Create `src/model/unet.py` with the U-Net architecture: encoder/decoder with skip connections, residual blocks at each resolution
    - Implement cross-attention layers at resolutions (32, 16, 8) for action conditioning
    - Implement timestep embedding (sinusoidal)
    - Support context_channels=12 (4 concatenated frames) as additional input channels
    - Channel multipliers: (1, 2, 4, 8) on base 128 channels, 2 residual blocks per level
    - _Requirements: 2.1, 2.3_

  - [x] 4.4 Implement DDIM sampling and FrameGenerator generate() method
    - Create `src/model/frame_generator.py` with `FrameGenerator(nn.Module)` wrapping the U-Net
    - Implement `forward()` for training (noise prediction)
    - Implement `generate()` using DDIM with configurable steps (10-20) and classifier-free guidance (scale 1.0-10.0, default 3.0)
    - Add input validation: reject context with channels < 12 or action IDs outside [0,5] with `InvalidInputError`
    - Ensure output tensor shape (B, 3, 256, 256) with values clamped to [0, 1]
    - _Requirements: 2.1, 2.2, 2.4, 2.5, 2.7_

  - [ ]* 4.5 Write property tests for valid model I/O (Property 6)
    - **Property 6: Valid Model Input Produces Valid Output**
    - Generate random context tensors (B, 12, 256, 256) in [0,1], random action embeddings (B, 64), random guidance scales in [1.0, 10.0], verify output is (B, 3, 256, 256) in [0,1]
    - Use a small model config for test speed
    - **Validates: Requirements 2.1, 2.2, 2.5**

  - [ ]* 4.6 Write property tests for invalid input rejection (Property 7)
    - **Property 7: Invalid Model Input Rejection**
    - Generate context tensors with channel dim < 12 and action IDs outside [0,5], verify appropriate error is raised
    - **Validates: Requirements 2.7**

- [x] 5. Implement Training_Pipeline
  - [x] 5.1 Implement training dataset and dataloader
    - Create `src/training/dataset.py` with a PyTorch Dataset that loads training tuples from the file system layout (session folders with frames/ and metadata.jsonl)
    - Return tensors: context_frames (4 consecutive frames concatenated), target_frame, action_id
    - Implement train/validation split (hold out `validation_set_size` tuples)
    - _Requirements: 3.1_

  - [x] 5.2 Implement training loop with diffusion objective
    - Create `src/training/pipeline.py` with `TrainingPipeline` class
    - Implement denoising diffusion training: sample random timesteps, add noise, predict noise, compute MSE loss
    - Support mixed-precision (FP16) via `torch.cuda.amp.GradScaler`
    - Implement gradient accumulation over `gradient_accumulation_steps` for effective batch size 64
    - Implement learning rate schedule with linear warmup over `lr_warmup_steps`
    - _Requirements: 3.1, 3.2, 3.6_

  - [x] 5.3 Implement checkpointing and training resumption
    - Implement `save_checkpoint(step)`: save model.pt, optimizer.pt, scheduler.pt, meta.json to `output_dir/step_{N}/`
    - Implement `load_checkpoint(path)`: restore model, optimizer, scheduler, step count
    - Checkpoint every `checkpoint_interval` steps
    - Handle write failures: retry once, halt if still failing
    - _Requirements: 3.3, 3.5_

  - [ ]* 5.4 Write property tests for checkpoint resume equivalence (Property 9)
    - **Property 9: Checkpoint Resume Equivalence**
    - Train small model for N steps, save checkpoint, resume, verify optimizer state, LR, and step counter match
    - **Validates: Requirements 3.5**

  - [ ]* 5.5 Write property tests for gradient accumulation (Property 10)
    - **Property 10: Gradient Accumulation Equivalence**
    - Compare accumulated gradients over K mini-batches vs single large batch, verify equivalence within FP16 tolerance
    - **Validates: Requirements 3.6**

  - [x] 5.6 Implement divergence detection and metric logging
    - Track moving average of loss over last 1,000 steps
    - If current loss > 10× moving average, halt and log divergence warning
    - Log loss, FID, LPIPS to TensorBoard every `log_interval` steps
    - _Requirements: 3.4, 3.7_

  - [ ]* 5.7 Write property tests for divergence detection (Property 11)
    - **Property 11: Divergence Detection**
    - Generate synthetic loss sequences with spikes >10× moving average, verify pipeline halts within 1 step of spike
    - **Validates: Requirements 3.7**

- [x] 6. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 7. Implement Inference_Pipeline
  - [x] 7.1 Implement frame buffer management and inference loop
    - Create `src/inference/pipeline.py` with `InferencePipeline` class
    - Implement `start_session()`: initialize Frame_Buffer with 4 empty-board frames from Data_Engine
    - Implement main inference loop: poll action, encode, generate frame via DDIM, update buffer
    - Target 5 FPS with DDIM steps configurable (10-20)
    - Handle timeout: if inference > 200ms, display last frame, don't update buffer until next successful generation
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.7_

  - [ ]* 7.2 Write property tests for frame buffer invariant (Property 12)
    - **Property 12: Frame Buffer Size Invariant**
    - Generate random frame sequences with simulated timeouts, verify buffer always has exactly 4 frames (most recent), and buffer is not updated on timeout
    - **Validates: Requirements 4.1, 4.7**

  - [x] 7.3 Implement action queue with most-recent-only policy
    - Implement `submit_action(action)`: queue action, retain only the most recent if multiple arrive during inference
    - After current inference completes, process queued action as next generation request
    - _Requirements: 4.6_

  - [ ]* 7.4 Write property tests for action queue (Property 13)
    - **Property 13: Action Queue Retains Only Most Recent**
    - Submit rapid actions during mock inference, verify only the last submitted action is processed
    - **Validates: Requirements 4.6**

  - [x] 7.5 Implement game-over detection
    - Implement confidence classifier stub (simple CNN binary classifier on generated frames)
    - Detect game-over when 10 consecutive frames exceed 0.8 confidence
    - On game-over: stop frame generation, signal display to show restart prompt
    - _Requirements: 6.3_

  - [ ]* 7.6 Write property tests for game-over detection (Property 15)
    - **Property 15: Game-Over Detection Threshold**
    - Generate sequences of confidence values, verify game-over triggers iff 10 consecutive values > 0.8
    - **Validates: Requirements 6.3**

  - [x] 7.7 Implement session recording
    - Record all (action, timestamp, frame_path) tuples during a session
    - Implement `stop()`: finalize recording, return `GameSession` object
    - _Requirements: 7.1_

  - [ ]* 7.8 Write property tests for session recording completeness (Property 16)
    - **Property 16: Session Recording Completeness**
    - Run variable-length action sequences, verify recorded session has exactly N actions, N timestamps, N frame paths in order
    - **Validates: Requirements 7.1**

- [x] 8. Implement Display_Window (pygame UI)
  - [x] 8.1 Implement pygame window with frame display and scaling
    - Create `src/display/window.py` with `DisplayWindow` class
    - Initialize pygame window at 256 × scale_factor (1x-4x, default 2x)
    - Implement `show_frame(frame)`: blit 256×256 RGB numpy array to surface with upscaling
    - Implement `close()`: quit pygame, free resources
    - _Requirements: 5.1_

  - [x] 8.2 Implement keyboard input capture and action mapping
    - Map keys: left→move_left, right→move_right, up→rotate_clockwise, Z→rotate_counterclockwise, space→hard_drop
    - Implement `poll_action()`: return action for last key-down event in frame interval, or no_op
    - Handle F3 toggle for debug overlay, Escape for session save and quit
    - _Requirements: 5.2, 5.3, 5.4, 5.5, 5.6_

  - [ ]* 8.3 Write property tests for key-to-action mapping (Property 14)
    - **Property 14: Key-to-Action Mapping**
    - Generate random key event sequences within intervals, verify result is the last mapped key's action or no_op
    - **Validates: Requirements 5.2, 5.4**

  - [x] 8.4 Implement game-over overlay and restart prompt
    - Implement `show_restart_prompt()`: overlay text on current frame indicating game-over
    - Handle Enter key → reset session, Escape key → save and quit
    - While prompt is displayed, stop generating new frames
    - _Requirements: 6.3, 6.4, 6.5, 6.6_

  - [x] 8.5 Implement debug overlay
    - Implement `show_debug_overlay(fps, latency_ms)`: render FPS and latency text on frame surface
    - Update FPS display every 500ms
    - _Requirements: 5.5_

- [x] 9. Implement Session Serializer
  - [x] 9.1 Implement session serialization and deserialization
    - Create `src/evaluation/session_serializer.py` with `SessionSerializer` class
    - Implement `save(session, output_dir)`: write session.json + frames as PNGs
    - Implement `load(session_path)`: read JSON, validate schema, return GameSession
    - Implement `validate_schema(data)`: check required fields, types, ranges; return error list
    - Reject invalid JSON with `SessionValidationError` listing specific violations
    - Save frames in lossless PNG format
    - _Requirements: 8.1, 8.3, 8.4, 8.5_

  - [ ]* 9.2 Write property tests for session round-trip (Property 17)
    - **Property 17: Session Serialization Round-Trip**
    - Generate random valid GameSession objects, serialize then deserialize, verify identical fields
    - **Validates: Requirements 8.3**

  - [ ]* 9.3 Write property tests for PNG lossless round-trip (Property 18)
    - **Property 18: PNG Lossless Round-Trip**
    - Generate random uint8 arrays of shape (256, 256, 3), save as PNG, reload, verify byte-for-byte equality
    - **Validates: Requirements 8.4**

  - [ ]* 9.4 Write property tests for invalid JSON rejection (Property 19)
    - **Property 19: Invalid Session JSON Rejection**
    - Generate mutated/corrupted JSON documents (missing fields, wrong types, out-of-range values, extra fields), verify SessionValidationError is raised with specific message
    - **Validates: Requirements 8.5**

- [x] 10. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Implement Evaluation Pipeline
  - [x] 11.1 Implement FID and LPIPS computation
    - Create `src/evaluation/metrics.py` with `EvaluationPipeline` class
    - Implement `compute_fid()`: compute Fréchet Inception Distance between generated and real frame distributions (minimum 10,000 frames)
    - Implement `compute_lpips()`: compute average LPIPS between consecutive frames across sessions (minimum 50 sessions, 500+ frames each)
    - _Requirements: 7.2, 7.3_

  - [x] 11.2 Implement piece-identity and line-clear metrics
    - Implement `compute_piece_identity()`: measure piece-shape preservation across non-rotation frames using a piece classifier (≥95% accuracy on validation set)
    - Implement `compute_line_clear_accuracy()`: compare line-clear events in generated vs ground-truth replays from Data_Engine (minimum 50 sessions)
    - _Requirements: 7.4, 7.5_

  - [x] 11.3 Implement evaluation report generation
    - Implement `generate_report(checkpoint_id)`: run all metrics, produce `EvaluationReport` with FID, LPIPS, piece-identity accuracy, line-clear accuracy, session/frame counts, and checkpoint ID
    - Save report as JSON to `evaluations/eval_<checkpoint_id>.json`
    - _Requirements: 7.6_

- [x] 12. Wire components together and implement main entry points
  - [x] 12.1 Implement main application entry point
    - Create `src/main.py` that wires InferencePipeline + DisplayWindow + SessionSerializer
    - Implement game loop: poll input → submit action → get frame → display
    - Handle session start, game-over/restart flow, and clean shutdown (Escape)
    - _Requirements: 4.1, 5.1, 5.6, 6.1, 6.3, 6.4, 6.5_

  - [x] 12.2 Implement data generation CLI entry point
    - Create `src/generate_data.py` CLI script to run Data_Engine dataset generation
    - Accept arguments: output_dir, num_sessions, policies
    - Print progress and summary statistics on completion
    - _Requirements: 1.2, 1.3, 1.4_

  - [x] 12.3 Implement training CLI entry point
    - Create `src/train.py` CLI script to launch TrainingPipeline
    - Accept arguments: config file or CLI overrides for learning rate, batch size, checkpoint dir, data dir, resume path
    - Wire up TensorBoard logging
    - _Requirements: 3.1, 3.3, 3.4, 3.5_

  - [x] 12.4 Implement evaluation CLI entry point
    - Create `src/evaluate.py` CLI script to run EvaluationPipeline on a checkpoint
    - Accept arguments: checkpoint path, sessions dir, output path
    - Print metrics summary to stdout, save full report as JSON
    - _Requirements: 7.2, 7.3, 7.4, 7.5, 7.6_

  - [ ]* 12.5 Write property tests for replay determinism (Property 20)
    - **Property 20: Replay Determinism**
    - Record a session with fixed seed, replay with same actions/seed/initial buffer, verify pixel-identical frames
    - **Validates: Requirements 8.2**

- [x] 13. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The project uses Python 3.10+, PyTorch, pygame, Hypothesis, and pytest
- GPU (RTX 3080+ with 10GB+ VRAM) is required for training and real-time inference
- Property tests targeting model inference (Properties 6, 7, 9, 10, 20) should use small model configs for speed

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1"] },
    { "id": 1, "tasks": ["1.2"] },
    { "id": 2, "tasks": ["2.1", "4.1"] },
    { "id": 3, "tasks": ["2.2", "2.3", "2.4", "4.2"] },
    { "id": 4, "tasks": ["2.5", "2.6", "4.3"] },
    { "id": 5, "tasks": ["2.7", "2.8", "2.9", "4.4"] },
    { "id": 6, "tasks": ["4.5", "4.6", "5.1"] },
    { "id": 7, "tasks": ["5.2", "5.3"] },
    { "id": 8, "tasks": ["5.4", "5.5", "5.6"] },
    { "id": 9, "tasks": ["5.7", "7.1"] },
    { "id": 10, "tasks": ["7.2", "7.3", "7.5", "7.7", "8.1"] },
    { "id": 11, "tasks": ["7.4", "7.6", "7.8", "8.2", "8.5", "9.1"] },
    { "id": 12, "tasks": ["8.3", "8.4", "9.2", "9.3", "9.4"] },
    { "id": 13, "tasks": ["11.1", "11.2"] },
    { "id": 14, "tasks": ["11.3", "12.1", "12.2", "12.3", "12.4"] },
    { "id": 15, "tasks": ["12.5"] }
  ]
}
```
