"""Dataset generation with gameplay policies.

Generates training datasets by running Tetris simulation sessions with
configurable policies (random, heuristic, recorded). Supports parallel
session generation via multiprocessing and writes output as PNG frames
with JSONL metadata per session.

Requirements: 1.2, 1.3, 1.4, 1.9
"""

import json
import logging
import multiprocessing
import random
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.data_models import Action, DataEngineConfig, DatasetManifest, GameState
from src.data_engine.renderer import render as render_256
from src.data_engine.renderer_small import render_small as render_64
from src.data_engine.tetris_sim import DataEngine, PIECE_SHAPES

logger = logging.getLogger(__name__)


# --- Gameplay Policies ---


def random_policy(state: GameState, rng: random.Random) -> Action:
    """Choose a random action uniformly from all 6 actions."""
    return Action(rng.randint(0, 5))


def heuristic_policy(state: GameState, rng: random.Random) -> Action:
    """A simple heuristic that tries to keep the board flat.

    Prefers moves that result in fewer holes and lower maximum height.
    Uses a simple evaluation: prefer hard drops when the piece is well-positioned,
    otherwise move toward the lowest column.
    """
    board = state.board
    piece_col = state.active_position[1]

    # Find the column heights
    heights = _get_column_heights(board)

    # Find the lowest column (best target for placement)
    min_height_col = int(np.argmin(heights))

    # Bias toward moving the piece to the lowest column
    if piece_col < min_height_col:
        return Action.MOVE_RIGHT
    elif piece_col > min_height_col:
        return Action.MOVE_LEFT
    else:
        # Piece is above the lowest column — drop it
        # Occasionally rotate to try different orientations
        if rng.random() < 0.2:
            return Action.ROTATE_CW
        return Action.HARD_DROP


def _get_column_heights(board: np.ndarray) -> np.ndarray:
    """Get the height of each column (number of rows from top to first filled cell)."""
    heights = np.zeros(board.shape[1], dtype=np.int32)
    for col in range(board.shape[1]):
        for row in range(board.shape[0]):
            if board[row, col] != 0:
                heights[col] = board.shape[0] - row
                break
    return heights


def recorded_policy(
    actions: List[Action], step_index: int
) -> Action:
    """Replay a pre-recorded list of actions.

    Returns NO_OP if step_index exceeds the recorded actions list.
    """
    if step_index < len(actions):
        return actions[step_index]
    return Action.NO_OP


# --- Session Generation ---


def _generate_single_session(args: Tuple) -> Optional[Dict]:
    """Generate a single game session. Designed to run in a worker process.

    Args:
        args: Tuple of (session_index, output_dir, policy_name, seed, recorded_actions)

    Returns:
        Dict with session stats or None if the session failed entirely.
    """
    session_index, output_dir, policy_name, seed, recorded_actions, frame_size = args

    session_id = str(uuid.uuid4())
    session_dir = Path(output_dir) / f"session_{session_index:04d}"
    frames_dir = session_dir / "frames"
    metadata_path = session_dir / "metadata.jsonl"

    try:
        frames_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.error(
            f"Failed to create session directory {session_dir}: {e}"
        )
        return None

    # Initialize simulation
    config = DataEngineConfig(frame_size=frame_size)
    engine = DataEngine(config)
    state = engine.reset(seed=seed)
    rng = random.Random(seed)

    # Select renderer based on frame size
    render = render_64 if frame_size <= 64 else render_256

    step_index = 0
    tuple_count = 0
    failed_tuples: List[Tuple[str, int]] = []

    # Open metadata file for writing
    try:
        metadata_file = open(metadata_path, "w")
    except OSError as e:
        logger.error(
            f"Failed to open metadata file for session {session_id}: {e}"
        )
        return None

    try:
        while not state.is_game_over:
            # Choose action based on policy
            if policy_name == "random":
                action = random_policy(state, rng)
            elif policy_name == "heuristic":
                action = heuristic_policy(state, rng)
            elif policy_name == "recorded":
                action = recorded_policy(recorded_actions or [], step_index)
                # End session if we've exhausted recorded actions
                if step_index >= len(recorded_actions or []):
                    break
            else:
                raise ValueError(f"Unknown policy: {policy_name}")

            # Step the simulation
            new_state, _, is_game_over = engine.step(action, state)

            # Render and save the frame
            frame = render(new_state)
            frame_filename = f"{step_index:06d}.png"
            frame_path = frames_dir / frame_filename

            if not _save_frame(frame, frame_path, session_id, step_index, failed_tuples):
                step_index += 1
                state = new_state
                continue

            # Write metadata line
            metadata_line = {
                "session_id": session_id,
                "step_index": step_index,
                "action": int(action),
                "board_state": new_state.board.tolist(),
                "active_piece": int(new_state.active_piece),
                "next_piece": int(new_state.next_piece),
                "score": new_state.score,
                "level": new_state.level,
                "lines_cleared": new_state.lines_cleared,
            }

            if not _write_metadata(
                metadata_file, metadata_line, session_id, step_index, failed_tuples
            ):
                step_index += 1
                state = new_state
                continue

            tuple_count += 1

            # Handle line-clear animation frames (only for 256×256 renderer)
            if engine.last_cleared_rows and frame_size > 64:
                anim_frames = engine.get_line_clear_animation_frames(
                    state, engine.last_cleared_rows
                )
                for anim_idx, anim_frame in enumerate(anim_frames):
                    anim_step = step_index + 1 + anim_idx
                    anim_filename = f"{anim_step:06d}.png"
                    anim_path = frames_dir / anim_filename

                    if not _save_frame(
                        anim_frame, anim_path, session_id, anim_step, failed_tuples
                    ):
                        continue

                    anim_metadata = {
                        "session_id": session_id,
                        "step_index": anim_step,
                        "action": int(Action.NO_OP),
                        "board_state": new_state.board.tolist(),
                        "active_piece": int(new_state.active_piece),
                        "next_piece": int(new_state.next_piece),
                        "score": new_state.score,
                        "level": new_state.level,
                        "lines_cleared": new_state.lines_cleared,
                    }

                    if _write_metadata(
                        metadata_file, anim_metadata, session_id, anim_step, failed_tuples
                    ):
                        tuple_count += 1

                # Advance step_index past animation frames
                step_index += len(anim_frames)

            step_index += 1
            state = new_state

    finally:
        metadata_file.close()

    # Log any failures
    for sid, tidx in failed_tuples:
        logger.warning(f"Write failure: session_id={sid}, tuple_index={tidx}")

    return {
        "session_id": session_id,
        "session_index": session_index,
        "policy": policy_name,
        "tuple_count": tuple_count,
        "failed_tuples": len(failed_tuples),
    }


def _save_frame(
    frame: np.ndarray,
    path: Path,
    session_id: str,
    step_index: int,
    failed_tuples: List[Tuple[str, int]],
) -> bool:
    """Save a frame as PNG. Returns True on success, False on failure."""
    try:
        img = Image.fromarray(frame, mode="RGB")
        img.save(path, format="PNG")
        return True
    except (OSError, IOError) as e:
        logger.error(
            f"Failed to write frame: session_id={session_id}, "
            f"tuple_index={step_index}, error={e}"
        )
        failed_tuples.append((session_id, step_index))
        return False


def _write_metadata(
    metadata_file,
    metadata_line: Dict,
    session_id: str,
    step_index: int,
    failed_tuples: List[Tuple[str, int]],
) -> bool:
    """Write a metadata line to JSONL. Returns True on success, False on failure."""
    try:
        metadata_file.write(json.dumps(metadata_line) + "\n")
        metadata_file.flush()
        return True
    except (OSError, IOError) as e:
        logger.error(
            f"Failed to write metadata: session_id={session_id}, "
            f"tuple_index={step_index}, error={e}"
        )
        failed_tuples.append((session_id, step_index))
        return False


# --- Main Interface ---


def generate_dataset(
    config: DataEngineConfig,
    num_sessions: int,
    recorded_actions: Optional[List[List[Action]]] = None,
    num_workers: Optional[int] = None,
    base_seed: Optional[int] = None,
) -> DatasetManifest:
    """Generate training dataset with configured policies.

    Creates a dataset by running Tetris simulations with the configured
    policies. Sessions are generated in parallel using multiprocessing.

    Args:
        config: Data engine configuration (policies, output_dir, etc.)
        num_sessions: Total number of sessions to generate.
        recorded_actions: Optional list of action sequences for "recorded" policy.
            Each inner list is a sequence of actions for one recorded session.
        num_workers: Number of parallel workers. Defaults to CPU count.
        base_seed: Base random seed for reproducibility. Each session gets
            base_seed + session_index as its seed.

    Returns:
        DatasetManifest summarizing the generated dataset.
    """
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if num_workers is None:
        num_workers = min(multiprocessing.cpu_count(), num_sessions)

    if base_seed is None:
        base_seed = random.randint(0, 2**31)

    # Distribute sessions across policies
    policies = config.policies
    if not policies:
        raise ValueError("At least one policy must be configured")

    # Validate policies
    valid_policies = {"random", "heuristic", "recorded"}
    for p in policies:
        if p not in valid_policies:
            raise ValueError(
                f"Unknown policy '{p}'. Supported policies: {sorted(valid_policies)}"
            )

    # Assign sessions to policies (round-robin)
    session_args = []
    recorded_idx = 0
    for i in range(num_sessions):
        policy = policies[i % len(policies)]
        seed = base_seed + i

        # Get recorded actions for this session if applicable
        session_recorded_actions = None
        if policy == "recorded" and recorded_actions:
            session_recorded_actions = recorded_actions[
                recorded_idx % len(recorded_actions)
            ]
            recorded_idx += 1

        session_args.append(
            (i, str(output_dir), policy, seed, session_recorded_actions, config.frame_size)
        )

    # Generate sessions (use multiprocessing for > 1 session)
    results: List[Optional[Dict]] = []
    if num_workers > 1 and num_sessions > 1:
        with multiprocessing.Pool(processes=num_workers) as pool:
            results = pool.map(_generate_single_session, session_args)
    else:
        # Sequential for single session or single worker (easier debugging)
        for args in session_args:
            results.append(_generate_single_session(args))

    # Aggregate results
    total_tuples = 0
    total_sessions = 0
    frames_per_policy: Dict[str, int] = {}

    for result in results:
        if result is None:
            continue
        total_sessions += 1
        total_tuples += result["tuple_count"]
        policy = result["policy"]
        frames_per_policy[policy] = (
            frames_per_policy.get(policy, 0) + result["tuple_count"]
        )

    manifest = DatasetManifest(
        total_tuples=total_tuples,
        total_sessions=total_sessions,
        policies_used=list(set(policies)),
        output_dir=output_dir,
        frames_per_policy=frames_per_policy,
    )

    # Write manifest.json
    manifest_data = {
        "total_tuples": manifest.total_tuples,
        "total_sessions": manifest.total_sessions,
        "policies_used": manifest.policies_used,
        "output_dir": str(manifest.output_dir),
        "frames_per_policy": manifest.frames_per_policy,
    }

    manifest_path = output_dir / "manifest.json"
    try:
        with open(manifest_path, "w") as f:
            json.dump(manifest_data, f, indent=2)
    except OSError as e:
        logger.error(f"Failed to write manifest.json: {e}")

    return manifest
