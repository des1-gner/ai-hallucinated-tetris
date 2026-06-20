"""Inference Pipeline — real-time frame generation loop.

Manages:
- Frame buffer (deque of 4 most recent frames)
- Action queuing with most-recent-only policy
- DDIM-based frame generation with latency budget
- Game-over detection via consecutive high-confidence frames
- Session recording (action, timestamp, frame_path)
"""

import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.data_models import Action, GameSession, InferenceConfig


class InferencePipeline:
    """Manages real-time frame generation from player actions.

    Supports running without a real model (model_path=None) for testing,
    in which case random frames are generated.
    """

    def __init__(self, model_path: Optional[Path], config: InferenceConfig) -> None:
        self.model_path = model_path
        self.config = config

        # Frame buffer: deque of exactly 4 frames (256x256x3 uint8)
        self._frame_buffer: deque = deque(maxlen=4)

        # Action queue: thread-safe, retains only the most recent action
        self._action_lock = threading.Lock()
        self._pending_action: Optional[str] = None

        # Game-over detection state
        self._consecutive_game_over_frames: int = 0
        self._game_over: bool = False

        # Session recording
        self._recording: List[Tuple[Action, str, Path]] = []
        self._session_id: str = ""
        self._session_seed: int = 0
        self._initial_frame_buffer: List[Path] = []

        # Current frame for display
        self._current_frame: np.ndarray = np.zeros((256, 256, 3), dtype=np.uint8)

        # Model (loaded if model_path provided)
        self._model = None
        self._encoder = None
        self._device = "cpu"
        self._frame_size = 64  # default for small model

        if model_path is not None:
            self._load_model(model_path)

    def start_session(self) -> GameSession:
        """Initialize Frame_Buffer with 4 empty-board frames and begin session.

        Returns:
            A new GameSession with empty initial state.
        """
        self._session_id = str(uuid.uuid4())
        self._session_seed = int(time.time() * 1000) % (2**31)
        self._recording = []
        self._consecutive_game_over_frames = 0
        self._game_over = False

        # Initialize frame buffer with 4 empty-board frames
        # When no model is loaded, use black frames (simulating empty board)
        empty_frame = self._generate_empty_board_frame()
        self._frame_buffer.clear()
        for _ in range(4):
            self._frame_buffer.append(empty_frame.copy())

        self._current_frame = empty_frame.copy()

        # Record initial frame buffer paths
        self._initial_frame_buffer = [
            Path(f"sessions/{self._session_id}/frames/init_{i:04d}.png")
            for i in range(4)
        ]

        return GameSession(
            session_id=self._session_id,
            actions=[],
            timestamps=[],
            frame_paths=[],
            random_seed=self._session_seed,
            initial_frame_buffer=self._initial_frame_buffer,
        )

    def submit_action(self, action: str) -> None:
        """Queue a player action for the next generation cycle.

        Only the most recent queued action is retained — any previously
        queued action is discarded.

        Args:
            action: Action name string (e.g., "move_left", "no_op").
        """
        with self._action_lock:
            self._pending_action = action

    def get_current_frame(self) -> np.ndarray:
        """Return the latest displayable frame (256x256 RGB uint8)."""
        return self._current_frame.copy()

    def is_game_over(self) -> bool:
        """Check if game-over has been detected.

        Game-over triggers when 10 consecutive frames exceed 0.8
        confidence from the game-over classifier.
        """
        return self._game_over

    def stop(self) -> GameSession:
        """Stop inference loop and return the recorded session.

        Returns:
            GameSession containing the full recording of the session.
        """
        actions = [entry[0] for entry in self._recording]
        timestamps = [entry[1] for entry in self._recording]
        frame_paths = [entry[2] for entry in self._recording]

        return GameSession(
            session_id=self._session_id,
            actions=actions,
            timestamps=timestamps,
            frame_paths=frame_paths,
            random_seed=self._session_seed,
            initial_frame_buffer=self._initial_frame_buffer,
        )

    def run_inference_step(self) -> None:
        """Execute one inference cycle: poll action, generate frame, update state.

        This is the main loop body — called externally at the target FPS rate.
        Handles:
        - Consuming the pending action (most-recent-only)
        - Generating a new frame via the model (or random if no model)
        - Enforcing the 200ms latency budget
        - Updating game-over detection
        - Recording the step
        """
        # Consume the pending action
        with self._action_lock:
            action_name = self._pending_action if self._pending_action else "no_op"
            self._pending_action = None

        # Convert action name to Action enum
        action_enum = self._action_name_to_enum(action_name)

        # Generate frame with latency budget enforcement
        start_time = time.time()
        new_frame = self._generate_frame(action_name)
        elapsed_ms = (time.time() - start_time) * 1000.0

        # Check latency budget
        if elapsed_ms <= self.config.latency_budget_ms:
            # Within budget: update buffer and current frame
            self._frame_buffer.append(new_frame)
            self._current_frame = new_frame.copy()
        else:
            # Exceeded budget: display last frame, don't update buffer
            # current_frame stays as-is (last valid frame)
            pass

        # Update game-over detection
        confidence = self._game_over_confidence(new_frame)
        if confidence > self.config.game_over_confidence_threshold:
            self._consecutive_game_over_frames += 1
        else:
            self._consecutive_game_over_frames = 0

        if self._consecutive_game_over_frames >= self.config.game_over_consecutive_frames:
            self._game_over = True

        # Record this step
        timestamp = datetime.now(timezone.utc).isoformat()
        frame_path = Path(
            f"sessions/{self._session_id}/frames/{len(self._recording):06d}.png"
        )
        self._recording.append((action_enum, timestamp, frame_path))

    def _generate_frame(self, action_name: str) -> np.ndarray:
        """Generate a new frame using the model or random fallback.

        Args:
            action_name: The action string to condition generation on.

        Returns:
            64x64x3 (or 256x256x3) uint8 numpy array.
        """
        if self._model is not None:
            return self._model_generate(action_name)
        else:
            # No model loaded — generate random frame for testing
            return np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)

    def _model_generate(self, action_name: str) -> np.ndarray:
        """Generate frame using the loaded FrameGenerator model."""
        import torch
        from src.model.action_encoder import ActionEncoder

        # Map Action enum names to ActionEncoder names
        name_map = {
            "move_left": "move_left",
            "move_right": "move_right",
            "rotate_cw": "rotate_clockwise",
            "rotate_ccw": "rotate_counterclockwise",
            "hard_drop": "hard_drop",
            "no_op": "no_op",
        }
        encoder_name = name_map.get(action_name, "no_op")

        # Get action ID
        action_id = ActionEncoder.action_to_id(encoder_name)
        action_tensor = torch.tensor([action_id], device=self._device)

        # Encode action
        with torch.no_grad():
            action_embedding = self._encoder(action_tensor)

        # Build context from frame buffer (4 frames → 12 channels)
        context_list = []
        for frame in self._frame_buffer:
            # Convert uint8 frame to float tensor [0, 1], shape (3, H, W)
            t = torch.from_numpy(frame).float() / 255.0
            t = t.permute(2, 0, 1)  # (H, W, C) → (C, H, W)
            context_list.append(t)

        # Concatenate along channel dim → (12, H, W), add batch dim → (1, 12, H, W)
        context_frames = torch.cat(context_list, dim=0).unsqueeze(0).to(self._device)

        # Generate
        with torch.no_grad():
            output = self._model.generate(
                context_frames,
                action_embedding,
                num_steps=self.config.ddim_steps,
                guidance_scale=self.config.guidance_scale,
            )

        # Convert back to uint8 numpy: (1, 3, H, W) → (H, W, 3) uint8
        frame = output[0].cpu().clamp(0, 1).permute(1, 2, 0).numpy()
        frame = (frame * 255).astype(np.uint8)
        return frame

    def _load_model(self, model_path: Path) -> None:
        """Load FrameGenerator and ActionEncoder from a training checkpoint."""
        import torch
        from src.data_models import ModelConfig
        from src.model.frame_generator import FrameGenerator
        from src.model.action_encoder import ActionEncoder

        # Determine device
        if torch.cuda.is_available():
            self._device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = "mps"
        else:
            self._device = "cpu"

        # Load checkpoint
        checkpoint_file = Path(model_path) / "checkpoint.pt"
        if not checkpoint_file.exists():
            print(f"Warning: checkpoint not found at {checkpoint_file}, running in random mode")
            return

        checkpoint = torch.load(checkpoint_file, map_location=self._device, weights_only=False)

        # Infer model config from state dict (use small model config)
        # The small model has model_channels=32, image_size=64
        config = ModelConfig(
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

        self._model = FrameGenerator(config)
        self._model.load_state_dict(checkpoint["frame_generator_state"])
        self._model.to(self._device)
        self._model.eval()

        self._encoder = ActionEncoder(embed_dim=config.action_embed_dim)
        self._encoder.load_state_dict(checkpoint["action_encoder_state"])
        self._encoder.to(self._device)
        self._encoder.eval()

        self._frame_size = config.image_size
        print(f"Model loaded from {model_path} (device: {self._device})")
        print(f"Frame size: {self._frame_size}×{self._frame_size}")

    def _generate_empty_board_frame(self) -> np.ndarray:
        """Generate a frame representing an empty Tetris board.

        Returns:
            Frame numpy array (frame_size × frame_size × 3 uint8).
        """
        if self._model is not None:
            # Use the small renderer for 64×64
            from src.data_engine.renderer_small import render_small
            from src.data_models import GameState, PieceType
            import numpy as np_local
            state = GameState(
                board=np_local.zeros((20, 10), dtype=np_local.int8),
                active_piece=PieceType.T,
                active_position=(0, 3),
                active_rotation=0,
                next_piece=PieceType.I,
                score=0,
                level=1,
                lines_cleared=0,
                is_game_over=False,
            )
            return render_small(state)
        return np.zeros((256, 256, 3), dtype=np.uint8)

    def _game_over_confidence(self, frame: np.ndarray) -> float:
        """Stub game-over classifier.

        Returns a confidence score [0.0, 1.0] indicating how likely
        the frame represents a game-over state.

        Currently always returns 0.0 — real classifier will be trained later.

        Args:
            frame: 256x256x3 uint8 frame to classify.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        return 0.0

    @staticmethod
    def _action_name_to_enum(action_name: str) -> Action:
        """Convert action name string to Action enum value.

        Args:
            action_name: One of the valid action name strings.

        Returns:
            Corresponding Action enum value.
        """
        mapping = {
            "move_left": Action.MOVE_LEFT,
            "move_right": Action.MOVE_RIGHT,
            "rotate_clockwise": Action.ROTATE_CW,
            "rotate_counterclockwise": Action.ROTATE_CCW,
            "hard_drop": Action.HARD_DROP,
            "no_op": Action.NO_OP,
        }
        return mapping.get(action_name, Action.NO_OP)
