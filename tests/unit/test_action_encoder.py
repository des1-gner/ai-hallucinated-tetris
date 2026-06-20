"""Unit tests for the ActionEncoder module."""

import pytest
import torch

from src.model.action_encoder import ActionEncoder


class TestActionEncoderForward:
    """Tests for ActionEncoder.forward() output shape and behavior."""

    def test_single_action_returns_correct_shape(self):
        """forward() with a single action ID returns shape (1, embed_dim)."""
        encoder = ActionEncoder(embed_dim=64)
        action_id = torch.tensor([0])
        output = encoder(action_id)
        assert output.shape == (1, 64)

    def test_batch_returns_correct_shape(self):
        """forward() with a batch of action IDs returns shape (B, embed_dim)."""
        encoder = ActionEncoder(embed_dim=64)
        action_ids = torch.tensor([0, 1, 2, 3, 4, 5])
        output = encoder(action_ids)
        assert output.shape == (6, 64)

    def test_custom_embed_dim(self):
        """forward() respects a custom embed_dim."""
        encoder = ActionEncoder(embed_dim=32)
        action_ids = torch.tensor([0, 5])
        output = encoder(action_ids)
        assert output.shape == (2, 32)

    def test_output_is_non_zero(self):
        """Embeddings should be non-zero after initialization (with high probability)."""
        encoder = ActionEncoder(embed_dim=64)
        for action_id in range(6):
            output = encoder(torch.tensor([action_id]))
            # nn.Embedding initializes from N(0,1), so all-zero is extremely unlikely
            assert output.abs().sum() > 0

    def test_deterministic_output(self):
        """Same action ID always produces the same embedding."""
        encoder = ActionEncoder(embed_dim=64)
        action_id = torch.tensor([3])
        out1 = encoder(action_id)
        out2 = encoder(action_id)
        assert torch.equal(out1, out2)


class TestActionToId:
    """Tests for ActionEncoder.action_to_id() class method."""

    def test_maps_all_valid_actions(self):
        """action_to_id() returns correct IDs for all valid action names."""
        expected = {
            "move_left": 0,
            "move_right": 1,
            "rotate_clockwise": 2,
            "rotate_counterclockwise": 3,
            "hard_drop": 4,
            "no_op": 5,
        }
        for action_name, expected_id in expected.items():
            assert ActionEncoder.action_to_id(action_name) == expected_id

    def test_raises_value_error_for_unknown_action(self):
        """action_to_id() raises ValueError for unrecognized action names."""
        with pytest.raises(ValueError, match="Unknown action"):
            ActionEncoder.action_to_id("fly")

    def test_raises_value_error_for_empty_string(self):
        """action_to_id() raises ValueError for empty string."""
        with pytest.raises(ValueError, match="Unknown action"):
            ActionEncoder.action_to_id("")

    def test_raises_value_error_for_wrong_case(self):
        """action_to_id() is case-sensitive — uppercase variants are invalid."""
        with pytest.raises(ValueError, match="Unknown action"):
            ActionEncoder.action_to_id("MOVE_LEFT")
