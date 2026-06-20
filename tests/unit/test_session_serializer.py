"""Unit tests for the SessionSerializer."""

import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data_models import Action, GameSession
from src.evaluation.session_serializer import SessionSerializer, SessionValidationError


def _create_test_frame(directory: Path, filename: str) -> Path:
    """Create a small test PNG frame and return its path."""
    frame_path = directory / filename
    img = Image.fromarray(
        np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8), mode="RGB"
    )
    img.save(frame_path, format="PNG")
    return frame_path


def _make_session(tmp_path: Path, num_actions: int = 3) -> GameSession:
    """Create a valid GameSession with actual frame files on disk."""
    frames_dir = tmp_path / "source_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    for i in range(num_actions):
        frame_paths.append(_create_test_frame(frames_dir, f"frame_{i:06d}.png"))

    init_buffer = []
    for i in range(4):
        init_buffer.append(_create_test_frame(frames_dir, f"init_{i:06d}.png"))

    return GameSession(
        session_id=str(uuid.uuid4()),
        actions=[Action.MOVE_LEFT, Action.ROTATE_CW, Action.HARD_DROP][:num_actions],
        timestamps=[
            "2024-01-15T10:30:00Z",
            "2024-01-15T10:30:01Z",
            "2024-01-15T10:30:02Z",
        ][:num_actions],
        frame_paths=frame_paths,
        random_seed=42,
        initial_frame_buffer=init_buffer,
    )


def _make_valid_json_data(session_id: str | None = None) -> dict:
    """Create a valid session JSON dict for testing."""
    return {
        "session_id": session_id or str(uuid.uuid4()),
        "actions": [0, 1, 2],
        "timestamps": [
            "2024-01-15T10:30:00Z",
            "2024-01-15T10:30:01Z",
            "2024-01-15T10:30:02Z",
        ],
        "frame_paths": ["frames/000000.png", "frames/000001.png", "frames/000002.png"],
        "random_seed": 42,
        "initial_frame_buffer": [
            "frames/init_000000.png",
            "frames/init_000001.png",
            "frames/init_000002.png",
            "frames/init_000003.png",
        ],
    }


class TestSessionSerializerSave:
    """Tests for SessionSerializer.save()."""

    def test_save_creates_session_json(self, tmp_path: Path) -> None:
        """save() creates session.json in the output directory."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)

        assert json_path.exists()
        assert json_path.name == "session.json"

    def test_save_json_has_correct_structure(self, tmp_path: Path) -> None:
        """session.json contains all required fields with correct types."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)

        with open(json_path) as f:
            data = json.load(f)

        assert data["session_id"] == session.session_id
        assert data["actions"] == [int(a) for a in session.actions]
        assert data["timestamps"] == session.timestamps
        assert data["random_seed"] == session.random_seed
        assert len(data["frame_paths"]) == len(session.frame_paths)
        assert len(data["initial_frame_buffer"]) == 4

    def test_save_uses_relative_frame_paths(self, tmp_path: Path) -> None:
        """Frame paths in JSON are relative to the JSON file's directory."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)

        with open(json_path) as f:
            data = json.load(f)

        for fp in data["frame_paths"]:
            assert not Path(fp).is_absolute()
            assert fp.startswith("frames/")

    def test_save_writes_png_frames(self, tmp_path: Path) -> None:
        """save() writes frame PNGs to the frames subdirectory."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        serializer.save(session, output_dir)

        frames_dir = output_dir / "frames"
        assert frames_dir.exists()
        # Check that frame files exist
        for i in range(len(session.frame_paths)):
            assert (frames_dir / f"{i:06d}.png").exists()

    def test_save_actions_as_integers(self, tmp_path: Path) -> None:
        """Actions are serialized as integers, not enum names."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)

        with open(json_path) as f:
            data = json.load(f)

        for action in data["actions"]:
            assert isinstance(action, int)
            assert 0 <= action <= 5


class TestSessionSerializerLoad:
    """Tests for SessionSerializer.load()."""

    def test_load_returns_game_session(self, tmp_path: Path) -> None:
        """load() returns a GameSession instance."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        assert isinstance(loaded, GameSession)

    def test_load_restores_session_id(self, tmp_path: Path) -> None:
        """load() correctly restores the session_id."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        assert loaded.session_id == session.session_id

    def test_load_restores_actions_as_enums(self, tmp_path: Path) -> None:
        """load() converts integer actions back to Action enums."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        for action in loaded.actions:
            assert isinstance(action, Action)
        assert loaded.actions == session.actions

    def test_load_restores_random_seed(self, tmp_path: Path) -> None:
        """load() correctly restores the random seed."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        assert loaded.random_seed == session.random_seed


class TestSessionRoundTrip:
    """Tests for save→load round-trip equivalence."""

    def test_round_trip_produces_equivalent_session(self, tmp_path: Path) -> None:
        """save then load produces a session with identical data."""
        session = _make_session(tmp_path)
        serializer = SessionSerializer()

        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        assert loaded.session_id == session.session_id
        assert loaded.actions == session.actions
        assert loaded.timestamps == session.timestamps
        assert loaded.random_seed == session.random_seed
        assert len(loaded.frame_paths) == len(session.frame_paths)
        assert len(loaded.initial_frame_buffer) == len(session.initial_frame_buffer)

    def test_round_trip_preserves_action_order(self, tmp_path: Path) -> None:
        """Round-trip preserves the ordering of actions."""
        session = _make_session(tmp_path)
        # Mix up actions
        session.actions = [Action.HARD_DROP, Action.NO_OP, Action.MOVE_RIGHT]
        session.frame_paths = session.frame_paths[:3]
        session.timestamps = session.timestamps[:3]

        serializer = SessionSerializer()
        output_dir = tmp_path / "output"
        json_path = serializer.save(session, output_dir)
        loaded = serializer.load(json_path)

        assert loaded.actions == [Action.HARD_DROP, Action.NO_OP, Action.MOVE_RIGHT]


class TestSessionValidation:
    """Tests for schema validation and error reporting."""

    def test_invalid_json_raises_validation_error(self, tmp_path: Path) -> None:
        """Non-JSON content raises SessionValidationError."""
        json_path = tmp_path / "session.json"
        json_path.write_text("not valid json {{{")

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert len(exc_info.value.errors) > 0
        assert "Invalid JSON" in exc_info.value.errors[0]

    def test_missing_required_field_detected(self, tmp_path: Path) -> None:
        """Missing required fields produce specific error messages."""
        data = _make_valid_json_data()
        del data["session_id"]
        del data["random_seed"]

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        error_text = " ".join(exc_info.value.errors)
        assert "session_id" in error_text
        assert "random_seed" in error_text

    def test_wrong_type_session_id_detected(self, tmp_path: Path) -> None:
        """Non-string session_id is detected."""
        data = _make_valid_json_data()
        data["session_id"] = 12345  # should be string

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert any("session_id" in e and "string" in e for e in exc_info.value.errors)

    def test_wrong_type_actions_detected(self, tmp_path: Path) -> None:
        """Non-array actions field is detected."""
        data = _make_valid_json_data()
        data["actions"] = "not an array"

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert any("actions" in e and "array" in e for e in exc_info.value.errors)

    def test_wrong_type_random_seed_detected(self, tmp_path: Path) -> None:
        """Non-integer random_seed is detected."""
        data = _make_valid_json_data()
        data["random_seed"] = "not_an_int"

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert any("random_seed" in e and "integer" in e for e in exc_info.value.errors)

    def test_out_of_range_action_detected(self, tmp_path: Path) -> None:
        """Action values outside [0, 5] are detected."""
        data = _make_valid_json_data()
        data["actions"] = [0, 6, -1]  # 6 and -1 are invalid

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        errors = exc_info.value.errors
        assert any("out of range" in e for e in errors)

    def test_initial_frame_buffer_wrong_count(self, tmp_path: Path) -> None:
        """initial_frame_buffer with != 4 items is detected."""
        data = _make_valid_json_data()
        data["initial_frame_buffer"] = ["a.png", "b.png"]  # only 2

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert any("exactly 4" in e for e in exc_info.value.errors)

    def test_extra_fields_detected(self, tmp_path: Path) -> None:
        """Additional fields beyond schema are detected."""
        data = _make_valid_json_data()
        data["unexpected_field"] = "surprise"

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        assert any("unexpected_field" in e for e in exc_info.value.errors)

    def test_validate_schema_returns_empty_for_valid(self) -> None:
        """validate_schema returns empty list for valid data."""
        data = _make_valid_json_data()
        serializer = SessionSerializer()

        errors = serializer.validate_schema(data)
        assert errors == []

    def test_multiple_errors_reported(self, tmp_path: Path) -> None:
        """Multiple validation errors are all reported at once."""
        data = {
            "session_id": 123,  # wrong type
            "actions": "invalid",  # wrong type
            # missing: timestamps, frame_paths, random_seed, initial_frame_buffer
        }

        json_path = tmp_path / "session.json"
        json_path.write_text(json.dumps(data))

        serializer = SessionSerializer()
        with pytest.raises(SessionValidationError) as exc_info:
            serializer.load(json_path)

        # Should have multiple errors
        assert len(exc_info.value.errors) >= 4
