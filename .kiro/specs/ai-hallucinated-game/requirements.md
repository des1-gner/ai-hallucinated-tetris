# Requirements Document

## Introduction

This project implements an AI-hallucinated Tetris-like puzzle game — a neural network that generates every visual frame of gameplay without a traditional game engine. Inspired by GameNGen (DOOM) and Oasis (Minecraft), this system applies the same "fully hallucinated game" concept to a puzzle game genre for the first time. The key research challenge is whether an AI model can maintain strict spatial-logic consistency (pieces fitting together, line clearing, gravity, scoring) purely through learned frame generation.

The system uses a conditional diffusion model trained on synthetic Tetris gameplay data. A Tetris engine generates millions of labeled (action, frame) pairs. The trained model then takes player input and previous frames as conditioning to generate the next visual frame at interactive rates (5-10 FPS). The player interacts via keyboard on a native desktop application.

## Glossary

- **Frame_Generator**: The conditional diffusion model that produces the next game frame given prior frames and player action
- **Data_Engine**: The Tetris simulation engine used to generate synthetic training data (state-action-frame tuples)
- **Inference_Pipeline**: The runtime system that accepts player input, conditions the Frame_Generator, and displays output frames
- **Game_Frame**: A single rendered image representing the current visual state of the hallucinated game
- **Action_Encoder**: The component that encodes discrete player actions (move left, move right, rotate, drop, no-op) into conditioning vectors for the Frame_Generator
- **Frame_Buffer**: The sliding window of recent frames used as temporal context for the Frame_Generator
- **Training_Pipeline**: The system that preprocesses synthetic data and trains the Frame_Generator model
- **Display_Window**: The native desktop window that presents generated frames to the player and captures keyboard input
- **Game_Session**: A continuous sequence of player interactions and generated frames from start to game-over

## Requirements

### Requirement 1: Synthetic Training Data Generation

**User Story:** As a researcher, I want to generate large-scale labeled Tetris gameplay data, so that I have sufficient training material for the frame generation model.

#### Acceptance Criteria

1. THE Data_Engine SHALL simulate standard Tetris gameplay with a 10-column by 20-row board, 7 standard tetrominoes (I, O, T, S, Z, J, L), gravity, line clearing, and game-over detection
2. WHEN a simulation step occurs, THE Data_Engine SHALL record the player action, the resulting game state, and a rendered 256x256 pixel RGB frame as a training tuple, storing each tuple as a PNG image file paired with a metadata record containing the action label and board state
3. THE Data_Engine SHALL support configurable gameplay policies including random actions, heuristic-based play, and recorded action sequences, selectable via a configuration parameter before generation begins
4. WHEN generating training data, THE Data_Engine SHALL produce a minimum of 1 million (action, frame) tuples spanning at least 500 distinct game sessions distributed across all configured gameplay policies
5. THE Data_Engine SHALL render frames with a deterministic visual layout comprising a grid background, colored tetrominoes where each piece type has a fixed assigned color, a next-piece preview area, a score display, and a level indicator, such that identical game states always produce pixel-identical frames
6. WHEN a line is cleared, THE Data_Engine SHALL render the clearing animation across 3 intermediate frames before showing the collapsed board state
7. THE Data_Engine SHALL execute simulation steps at a fixed rate of 10 steps per second of simulated game time, where each step advances gravity, processes the current action, and produces one training tuple
8. IF a game-over state is detected during training data generation, THEN THE Data_Engine SHALL record the final game-over frame, reset the board to an empty state, and begin a new game session automatically
9. IF the Data_Engine fails to write a training tuple to storage, THEN THE Data_Engine SHALL log the failure with the session identifier and tuple index, skip the failed tuple, and continue generation without interruption

### Requirement 2: Frame Generation Model Architecture

**User Story:** As a researcher, I want a conditional diffusion model that generates game frames from prior context and player actions, so that the game can be played without a traditional engine.

#### Acceptance Criteria

1. THE Frame_Generator SHALL accept a conditioning input consisting of the 4 most recent Game_Frames (each 256x256 RGB, 8-bit per channel) concatenated along the channel dimension, and the current player action encoded by the Action_Encoder
2. THE Frame_Generator SHALL output a single 256x256 pixel RGB Game_Frame (8-bit per channel, value range 0-255) representing the next visual game state
3. THE Frame_Generator SHALL use a U-Net architecture with cross-attention layers for action conditioning
4. WHEN generating a frame, THE Frame_Generator SHALL complete inference within 200 milliseconds on a single GPU with at least 10 GB VRAM and compute capability equivalent to or greater than the NVIDIA RTX 3080
5. THE Frame_Generator SHALL support classifier-free guidance with a configurable guidance scale from 1.0 to 10.0, defaulting to 3.0, where higher values increase adherence to action conditioning at the cost of increased inference time
6. THE Action_Encoder SHALL encode 6 discrete actions (move_left, move_right, rotate_clockwise, rotate_counterclockwise, hard_drop, no_op) into a learned embedding vector
7. IF the Frame_Generator receives a conditioning input with fewer than 4 Game_Frames or an unrecognized action, THEN THE Frame_Generator SHALL reject the input and return an error indication specifying the invalid parameter

### Requirement 3: Model Training Pipeline

**User Story:** As a researcher, I want a robust training pipeline, so that I can train and iterate on the Frame_Generator model efficiently.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train the Frame_Generator using a denoising diffusion objective conditioned on prior frames and encoded actions
2. THE Training_Pipeline SHALL support mixed-precision (FP16) training to reduce memory usage and training time
3. THE Training_Pipeline SHALL checkpoint the model weights, optimizer state, learning rate schedule, and training step count every 10,000 training steps to a configurable output directory
4. THE Training_Pipeline SHALL log training metrics (loss, FID score on a validation set of at least 5,000 held-out frames, LPIPS) to a local TensorBoard instance at an interval of every 1,000 training steps
5. WHEN training resumes from a checkpoint, THE Training_Pipeline SHALL restore the optimizer state, learning rate schedule, and training step count such that continued training produces equivalent results to uninterrupted training
6. THE Training_Pipeline SHALL support training on a single GPU with gradient accumulation for effective batch sizes up to 64
7. IF the training loss exceeds 10x the moving average of the last 1,000 steps, THEN THE Training_Pipeline SHALL halt training and log a divergence warning with the current step count and loss value

### Requirement 4: Real-Time Inference Pipeline

**User Story:** As a player, I want to see responsive visual frames when I press keys, so that the game feels interactive and playable.

#### Acceptance Criteria

1. THE Inference_Pipeline SHALL maintain a Frame_Buffer of the 4 most recently generated frames as temporal context
2. WHEN a player action is received, THE Inference_Pipeline SHALL generate and display the next Game_Frame within 200 milliseconds
3. WHILE no player action is received, THE Inference_Pipeline SHALL generate frames using the no_op action at a minimum rate of 4 frames per second and a maximum rate of 6 frames per second
4. THE Inference_Pipeline SHALL use DDIM sampling with a reduced step count (10-20 steps) to maintain frame generation within the 200-millisecond latency bound
5. IF the Frame_Generator inference exceeds 200 milliseconds, THEN THE Inference_Pipeline SHALL display the most recently generated frame, continue generating the pending frame, and upon completion insert the pending frame into the Frame_Buffer without displaying it
6. IF a player action is received while the Frame_Generator is already processing a prior request, THEN THE Inference_Pipeline SHALL queue the new action and process it as the next generation request after the current inference completes, discarding any intermediate queued actions so that only the most recent queued action is retained
7. WHILE the Inference_Pipeline displays a repeated frame due to an inference timeout, THE Inference_Pipeline SHALL NOT update the Frame_Buffer until the next successfully generated frame is available

### Requirement 5: Player Input and Display

**User Story:** As a player, I want to control the game with standard keyboard inputs and see the hallucinated game in a desktop window, so that the experience feels like playing a real game.

#### Acceptance Criteria

1. THE Display_Window SHALL render generated Game_Frames in a resizable native window at the generated resolution (256x256) with integer upscaling options of 1x, 2x, 3x, and 4x, defaulting to 2x (512x512)
2. THE Display_Window SHALL capture keyboard input mapping: left arrow to move_left, right arrow to move_right, up arrow to rotate_clockwise, Z key to rotate_counterclockwise, spacebar to hard_drop
3. WHILE no mapped key is pressed during a frame interval, THE Display_Window SHALL send the no_op action to the Inference_Pipeline for that interval
4. WHEN multiple mapped keys are pressed within the same frame interval (200 milliseconds at 5 FPS), THE Display_Window SHALL process only the last key-down event received chronologically as the current action
5. WHEN the F3 key is pressed, THE Display_Window SHALL toggle a debug overlay displaying the current frames-per-second rate (updated every 500 milliseconds) and most recent inference latency in milliseconds
6. WHEN the Escape key is pressed, THE Display_Window SHALL serialize the current Game_Session to disk, terminate the Game_Session, and close the application within 2 seconds

### Requirement 6: Game Session Management

**User Story:** As a player, I want to start a new game and play until game-over, so that I can experience a complete hallucinated Tetris session.

#### Acceptance Criteria

1. WHEN a Game_Session starts, THE Inference_Pipeline SHALL initialize the Frame_Buffer with 4 frames of an empty Tetris board generated by the Data_Engine
2. THE Frame_Generator SHALL produce game-over states (board filled to top rows) that achieve an FID score no worse than 1.5x the overall model FID score when compared against game-over frames from the training data
3. WHEN a trained game-over classifier reports confidence above 0.8 on generated frames for 10 consecutive frames, THE Inference_Pipeline SHALL detect game-over and display a restart prompt overlay in the Display_Window indicating the session has ended
4. WHEN the player presses the Enter key at the restart prompt, THE Inference_Pipeline SHALL reset the Frame_Buffer and begin a new Game_Session
5. IF the player presses the Escape key at the restart prompt, THEN THE Inference_Pipeline SHALL terminate the Game_Session and close the application
6. WHILE the restart prompt is displayed, THE Inference_Pipeline SHALL stop generating new frames and hold the last generated Game_Frame in the Display_Window

### Requirement 7: Visual Consistency Evaluation

**User Story:** As a researcher, I want to measure how well the model maintains game-logic consistency, so that I can evaluate the quality of the hallucinated game.

#### Acceptance Criteria

1. THE Inference_Pipeline SHALL support recording full Game_Sessions as sequences of (action, generated_frame) tuples for offline analysis
2. THE Training_Pipeline SHALL compute FID (Fréchet Inception Distance) between generated frame distributions and real Tetris frame distributions on a held-out test set of at least 10,000 frames sampled from Data_Engine gameplay trajectories not used during training
3. THE Training_Pipeline SHALL compute frame-to-frame temporal consistency scores using LPIPS (Learned Perceptual Image Patch Similarity) between consecutive generated frames, averaged over a minimum of 50 generated Game_Sessions each containing at least 500 frames
4. WHEN evaluating consistency, THE Training_Pipeline SHALL measure piece-identity preservation (the active piece maintains its shape across consecutive frames where no rotation occurs) using a piece-classifier that achieves at least 95% classification accuracy on a labeled validation set of Data_Engine frames before being applied to generated frames
5. THE Training_Pipeline SHALL report line-clear accuracy by comparing detected line-clear events in generated sequences against ground-truth events obtained by replaying the same input action sequences through the Data_Engine, computed over a minimum of 50 generated Game_Sessions
6. WHEN an evaluation run completes, THE Training_Pipeline SHALL produce a structured evaluation report containing all computed metric values, the number of sessions and frames evaluated, and the model checkpoint identifier used

### Requirement 8: Serialization and Reproducibility

**User Story:** As a researcher, I want to save and replay game sessions, so that I can analyze model behavior and share results.

#### Acceptance Criteria

1. THE Inference_Pipeline SHALL serialize each Game_Session as a JSON file containing the ordered list of actions, ISO 8601 timestamps for each action, the random seed used for inference noise, and relative file paths to generated frames stored alongside the JSON file
2. WHEN a serialized Game_Session is loaded, THE Inference_Pipeline SHALL replay the session by re-conditioning the Frame_Generator with the recorded actions, initial Frame_Buffer, and the stored random seed to produce deterministic output
3. FOR ALL valid Game_Session JSON files, serializing then deserializing SHALL produce a session object with identical action sequences, timestamps, and frame path lists (round-trip property)
4. THE Inference_Pipeline SHALL save generated frames in lossless PNG format to preserve pixel-exact values for evaluation
5. IF a Game_Session JSON file fails schema validation on load, THEN THE Inference_Pipeline SHALL reject the file and report the specific validation error without crashing
