"""Frame Generator module — wraps U-Net with DDIM sampling for inference.

Implements:
- forward() for training (noise prediction via U-Net)
- generate() for inference using DDIM sampling with classifier-free guidance
- Input validation for context frames and action embeddings
"""

from typing import Optional

import torch
import torch.nn as nn

from src.data_models import ModelConfig
from src.model.unet import UNet


class InvalidInputError(Exception):
    """Raised when Frame_Generator receives invalid conditioning input."""

    pass


class FrameGenerator(nn.Module):
    """Conditional U-Net diffusion model for frame generation.

    Wraps the U-Net backbone and provides:
    - forward() for training: predicts noise given noisy frame, timestep, context, action
    - generate() for inference: DDIM sampling with classifier-free guidance
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.unet = UNet(config)

        # Linear beta schedule for 1000 diffusion steps
        self.num_train_timesteps = 1000
        betas = torch.linspace(1e-4, 0.02, self.num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Register as buffers so they move with the model to GPU
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)

    def forward(
        self,
        noisy_frame: torch.Tensor,
        timestep: torch.Tensor,
        context_frames: torch.Tensor,
        action_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Predict noise for denoising step (used during training).

        Args:
            noisy_frame: (B, 3, H, W) noised target frame.
            timestep: (B,) diffusion timestep indices.
            context_frames: (B, 12, H, W) concatenated context frames.
            action_embedding: (B, action_embed_dim) encoded action.

        Returns:
            Predicted noise tensor (B, 3, H, W).
        """
        return self.unet(noisy_frame, timestep, context_frames, action_embedding)

    @torch.no_grad()
    def generate(
        self,
        context_frames: torch.Tensor,
        action_embedding: torch.Tensor,
        num_steps: int = 15,
        guidance_scale: float = 3.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate a frame using DDIM sampling with classifier-free guidance.

        Args:
            context_frames: (B, 12, H, W) concatenated context frames.
            action_embedding: (B, embed_dim) encoded action embedding.
            num_steps: Number of DDIM sampling steps (10-20 recommended).
            guidance_scale: CFG scale (1.0 = no guidance, default 3.0).
            generator: Optional torch.Generator for reproducible sampling.

        Returns:
            Generated frame (B, 3, H, W) with values clamped to [0, 1].

        Raises:
            InvalidInputError: If context_frames has fewer than 12 channels
                or action_embedding has invalid shape.
        """
        # --- Input validation ---
        if context_frames.dim() < 2 or context_frames.shape[1] < 12:
            raise InvalidInputError(
                f"Expected context_frames with at least 12 channels (4 frames × 3 RGB), "
                f"got {context_frames.shape[1] if context_frames.dim() >= 2 else 0} channels."
            )

        # Validate action embedding dimension
        if action_embedding.dim() < 2 or action_embedding.shape[1] != self.config.action_embed_dim:
            raise InvalidInputError(
                f"Expected action_embedding with {self.config.action_embed_dim} dimensions, "
                f"got shape {action_embedding.shape}."
            )

        device = context_frames.device
        batch_size = context_frames.shape[0]
        h, w = context_frames.shape[2], context_frames.shape[3]

        # --- Compute DDIM timestep schedule ---
        # Evenly-spaced timesteps from 0 to num_train_timesteps-1
        step_indices = torch.linspace(
            self.num_train_timesteps - 1, 0, num_steps, device=device
        ).long()

        # --- Start from pure noise ---
        x_t = torch.randn(
            batch_size, 3, h, w, device=device, generator=generator
        )

        # Unconditioned embedding (zeros) for CFG
        uncond_embedding = torch.zeros_like(action_embedding)

        # --- DDIM sampling loop ---
        for i in range(len(step_indices)):
            t = step_indices[i]
            t_batch = t.expand(batch_size)

            # Classifier-free guidance: two forward passes
            noise_cond = self.unet(x_t, t_batch, context_frames, action_embedding)
            noise_uncond = self.unet(x_t, t_batch, context_frames, uncond_embedding)

            # Combined prediction
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

            # DDIM update step
            alpha_t = self.alphas_cumprod[t]

            if i < len(step_indices) - 1:
                t_prev = step_indices[i + 1]
                alpha_t_prev = self.alphas_cumprod[t_prev]
            else:
                # Final step: alpha at t=0 is ~1.0
                alpha_t_prev = torch.tensor(1.0, device=device)

            # Predicted x_0
            sqrt_alpha_t = alpha_t.sqrt()
            sqrt_one_minus_alpha_t = (1.0 - alpha_t).sqrt()
            x_0_pred = (x_t - sqrt_one_minus_alpha_t * noise_pred) / sqrt_alpha_t

            # DDIM deterministic step (eta=0)
            sqrt_alpha_t_prev = alpha_t_prev.sqrt()
            sqrt_one_minus_alpha_t_prev = (1.0 - alpha_t_prev).sqrt()
            x_t = sqrt_alpha_t_prev * x_0_pred + sqrt_one_minus_alpha_t_prev * noise_pred

        # Clamp output to [0, 1]
        output = x_t.clamp(0.0, 1.0)
        return output
