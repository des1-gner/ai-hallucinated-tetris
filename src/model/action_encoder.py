"""Action Encoder module — maps discrete player actions to learned embedding vectors."""

from typing import ClassVar, List

import torch
import torch.nn as nn


class ActionEncoder(nn.Module):
    """Learned embedding for discrete player actions."""

    ACTIONS: ClassVar[List[str]] = [
        "move_left",
        "move_right",
        "rotate_clockwise",
        "rotate_counterclockwise",
        "hard_drop",
        "no_op",
    ]

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.embedding = nn.Embedding(num_embeddings=6, embedding_dim=embed_dim)

    def forward(self, action_id: torch.Tensor) -> torch.Tensor:
        """Encode action index to embedding vector.

        Args:
            action_id: (B,) tensor of action indices [0..5].

        Returns:
            (B, embed_dim) embedding vector.
        """
        return self.embedding(action_id)

    @classmethod
    def action_to_id(cls, action_name: str) -> int:
        """Convert action name string to integer ID.

        Args:
            action_name: One of the valid action strings in ACTIONS.

        Returns:
            Integer ID corresponding to the action.

        Raises:
            ValueError: If action_name is not a recognized action.
        """
        try:
            return cls.ACTIONS.index(action_name)
        except ValueError:
            raise ValueError(
                f"Unknown action: '{action_name}'. "
                f"Valid actions are: {cls.ACTIONS}"
            )
