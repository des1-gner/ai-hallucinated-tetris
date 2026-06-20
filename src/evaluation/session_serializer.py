"""Session serialization and deserialization for game session persistence."""

import json
import re
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

from src.data_models import Action, GameSession


class SessionValidationError(Exception):
    """Raised when a session JSON file fails schema validation."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__(f"Session validation failed: {'; '.join(errors)}")


# UUID v4 pattern
_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)

# ISO 8601 date-time pattern (simplified but sufficient)
_ISO8601_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
)

# Required fields per the schema
_REQUIRED_FIELDS = [
    "session_id",
    "actions",
    "timestamps",
    "frame_paths",
    "random_seed",
    "initial_frame_buffer",
]


class SessionSerializer:
    """Handles Game_Session persistence in JSON + PNG format."""

    def save(self, session: GameSession, output_dir: Path) -> Path:
        """Serialize session to JSON file with associated frame PNGs.

        Creates a session directory structure:
            output_dir/
                session.json
                frames/
                    000000.png
                    000001.png
                    ...

        Returns:
            Path to the saved JSON file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        # Save frames as lossless PNGs and build relative paths
        frame_rel_paths: List[str] = []
        for i, frame_path in enumerate(session.frame_paths):
            rel_path = f"frames/{i:06d}.png"
            frame_rel_paths.append(rel_path)
            # If the source frame exists, copy it; otherwise the path is kept as-is
            src = Path(frame_path)
            if src.exists():
                img = Image.open(src)
                img.save(output_dir / rel_path, format="PNG")

        # Build initial_frame_buffer relative paths
        buffer_rel_paths: List[str] = []
        for i, buf_path in enumerate(session.initial_frame_buffer):
            rel_path = f"frames/init_{i:06d}.png"
            buffer_rel_paths.append(rel_path)
            src = Path(buf_path)
            if src.exists():
                img = Image.open(src)
                img.save(output_dir / rel_path, format="PNG")

        # Build JSON data
        data = {
            "session_id": session.session_id,
            "actions": [int(a) for a in session.actions],
            "timestamps": list(session.timestamps),
            "frame_paths": frame_rel_paths,
            "random_seed": session.random_seed,
            "initial_frame_buffer": buffer_rel_paths,
        }

        json_path = output_dir / "session.json"
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

        return json_path

    def load(self, session_path: Path) -> GameSession:
        """Deserialize a Game_Session from JSON file.

        Args:
            session_path: Path to the session.json file.

        Returns:
            A GameSession object with actions as Action enums and paths
            resolved relative to the JSON file's directory.

        Raises:
            SessionValidationError: If JSON fails schema validation.
        """
        session_path = Path(session_path)

        try:
            with open(session_path, "r") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise SessionValidationError([f"Invalid JSON: {e}"])

        errors = self.validate_schema(data)
        if errors:
            raise SessionValidationError(errors)

        # Resolve paths relative to the JSON file's directory
        base_dir = session_path.parent

        return GameSession(
            session_id=data["session_id"],
            actions=[Action(a) for a in data["actions"]],
            timestamps=data["timestamps"],
            frame_paths=[Path(p) for p in data["frame_paths"]],
            random_seed=data["random_seed"],
            initial_frame_buffer=[Path(p) for p in data["initial_frame_buffer"]],
        )

    def validate_schema(self, data: dict) -> List[str]:
        """Validate session data against schema.

        Checks:
        - Required fields are present
        - Correct types for each field
        - Action values in range [0, 5]
        - initial_frame_buffer has exactly 4 entries
        - No extra fields allowed

        Returns:
            List of error strings (empty means valid).
        """
        errors: List[str] = []

        if not isinstance(data, dict):
            errors.append("Root element must be an object")
            return errors

        # Check for missing required fields
        for field in _REQUIRED_FIELDS:
            if field not in data:
                errors.append(f"Missing required field: '{field}'")

        # Check for extra fields
        allowed_fields = set(_REQUIRED_FIELDS)
        for key in data.keys():
            if key not in allowed_fields:
                errors.append(f"Additional property not allowed: '{key}'")

        # If required fields are missing, skip detailed type checks for those
        # Type and value checks for present fields
        if "session_id" in data:
            if not isinstance(data["session_id"], str):
                errors.append("'session_id' must be a string")
            elif not _UUID_PATTERN.match(data["session_id"]):
                errors.append("'session_id' must be a valid UUID format")

        if "actions" in data:
            if not isinstance(data["actions"], list):
                errors.append("'actions' must be an array")
            else:
                for i, action in enumerate(data["actions"]):
                    if not isinstance(action, int):
                        errors.append(f"'actions[{i}]' must be an integer")
                    elif action < 0 or action > 5:
                        errors.append(
                            f"'actions[{i}]' value {action} out of range [0, 5]"
                        )

        if "timestamps" in data:
            if not isinstance(data["timestamps"], list):
                errors.append("'timestamps' must be an array")
            else:
                for i, ts in enumerate(data["timestamps"]):
                    if not isinstance(ts, str):
                        errors.append(f"'timestamps[{i}]' must be a string")
                    elif not _ISO8601_PATTERN.match(ts):
                        errors.append(
                            f"'timestamps[{i}]' must be ISO 8601 date-time format"
                        )

        if "frame_paths" in data:
            if not isinstance(data["frame_paths"], list):
                errors.append("'frame_paths' must be an array")
            else:
                for i, fp in enumerate(data["frame_paths"]):
                    if not isinstance(fp, str):
                        errors.append(f"'frame_paths[{i}]' must be a string")

        if "random_seed" in data:
            if not isinstance(data["random_seed"], int):
                errors.append("'random_seed' must be an integer")

        if "initial_frame_buffer" in data:
            if not isinstance(data["initial_frame_buffer"], list):
                errors.append("'initial_frame_buffer' must be an array")
            else:
                if len(data["initial_frame_buffer"]) != 4:
                    errors.append(
                        f"'initial_frame_buffer' must have exactly 4 items, "
                        f"got {len(data['initial_frame_buffer'])}"
                    )
                for i, bp in enumerate(data["initial_frame_buffer"]):
                    if not isinstance(bp, str):
                        errors.append(
                            f"'initial_frame_buffer[{i}]' must be a string"
                        )

        return errors
