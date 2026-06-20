"""Training Pipeline — implements denoising diffusion training with mixed precision and gradient accumulation.

Key features:
- Denoising diffusion objective: sample timestep, add noise, predict noise, MSE loss
- Mixed-precision training (FP16) via torch.cuda.amp.GradScaler
- Gradient accumulation for effective batch size 64
- Linear warmup learning rate schedule
"""

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.data_models import ModelConfig, TrainingConfig
from src.model.action_encoder import ActionEncoder
from src.model.frame_generator import FrameGenerator


class TrainingPipeline:
    """Diffusion model training pipeline with gradient accumulation and mixed precision.

    Accepts an external DataLoader so it doesn't depend on a specific dataset at init.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

        # Device selection: CUDA > MPS > CPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        # Build models
        self.frame_generator = FrameGenerator(config.model).to(self.device)
        self.action_encoder = ActionEncoder(embed_dim=config.model.action_embed_dim).to(self.device)

        # Optimizer
        params = list(self.frame_generator.parameters()) + list(self.action_encoder.parameters())
        self.optimizer = AdamW(params, lr=config.learning_rate)

        # LR scheduler with linear warmup
        self.scheduler = self._create_lr_scheduler()

        # Mixed precision scaler (only for CUDA)
        self.scaler: Optional[torch.amp.GradScaler] = None
        if config.mixed_precision and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda")

        # Training state
        self.global_step = 0
        self.accumulation_count = 0

    def _create_lr_scheduler(self) -> LambdaLR:
        """Create linear warmup LR scheduler."""
        warmup_steps = self.config.lr_warmup_steps

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            return 1.0

        return LambdaLR(self.optimizer, lr_lambda)

    def train_step(self, batch: tuple) -> float:
        """Execute a single training step (forward + backward).

        Handles gradient accumulation internally. The optimizer step only occurs
        every `gradient_accumulation_steps` calls.

        Args:
            batch: Tuple of (context_frames, target_frame, action_id)
                - context_frames: (B, 12, H, W) float tensor
                - target_frame: (B, 3, H, W) float tensor
                - action_id: (B,) long tensor of action indices

        Returns:
            Loss value (float) for this micro-batch.
        """
        self.frame_generator.train()
        self.action_encoder.train()

        context_frames, target_frame, action_id = batch
        context_frames = context_frames.to(self.device)
        target_frame = target_frame.to(self.device)
        action_id = action_id.to(self.device)

        # Resize frames if model expects a different resolution than data
        target_size = self.config.model.image_size
        if target_frame.shape[-1] != target_size:
            context_frames = torch.nn.functional.interpolate(
                context_frames, size=(target_size, target_size), mode="bilinear", align_corners=False
            )
            target_frame = torch.nn.functional.interpolate(
                target_frame, size=(target_size, target_size), mode="bilinear", align_corners=False
            )

        batch_size = target_frame.shape[0]

        # Encode action
        action_embedding = self.action_encoder(action_id)

        # Sample random timesteps
        timesteps = torch.randint(
            0, self.frame_generator.num_train_timesteps, (batch_size,), device=self.device
        )

        # Add noise to target frame at sampled timesteps
        noise = torch.randn_like(target_frame)
        noisy_frame = self._add_noise(target_frame, noise, timesteps)

        # Forward pass with optional mixed precision
        use_amp = self.scaler is not None
        with torch.amp.autocast("cuda", enabled=use_amp):
            noise_pred = self.frame_generator(noisy_frame, timesteps, context_frames, action_embedding)
            loss = nn.functional.mse_loss(noise_pred, noise)
            # Scale loss by accumulation steps for correct gradient magnitude
            scaled_loss = loss / self.config.gradient_accumulation_steps

        # Backward pass
        if use_amp:
            self.scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        self.accumulation_count += 1

        # Step optimizer when accumulation threshold is reached
        if self.accumulation_count >= self.config.gradient_accumulation_steps:
            if use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            self.optimizer.zero_grad()
            self.scheduler.step()
            self.global_step += 1
            self.accumulation_count = 0

        return loss.item()

    def _add_noise(
        self, x_0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Add noise to clean data according to diffusion schedule.

        q(x_t | x_0) = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        Args:
            x_0: (B, C, H, W) clean data.
            noise: (B, C, H, W) Gaussian noise.
            timesteps: (B,) timestep indices.

        Returns:
            Noised data at the given timesteps.
        """
        alphas_cumprod = self.frame_generator.alphas_cumprod.to(x_0.device)
        sqrt_alpha_bar = alphas_cumprod[timesteps].sqrt()
        sqrt_one_minus_alpha_bar = (1.0 - alphas_cumprod[timesteps]).sqrt()

        # Reshape for broadcasting: (B,) -> (B, 1, 1, 1)
        while sqrt_alpha_bar.dim() < x_0.dim():
            sqrt_alpha_bar = sqrt_alpha_bar.unsqueeze(-1)
            sqrt_one_minus_alpha_bar = sqrt_one_minus_alpha_bar.unsqueeze(-1)

        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

    def train(self, dataloader: DataLoader, resume_from: Optional[Path] = None) -> None:
        """Run the full training loop.

        Args:
            dataloader: DataLoader yielding (context_frames, target_frame, action_id) tuples.
            resume_from: Optional path to a checkpoint to resume training from.
        """
        if resume_from is not None:
            self._load_checkpoint(resume_from)

        self.optimizer.zero_grad()

        data_iter = iter(dataloader)
        import time
        step_start = time.time()
        micro_batch_count = 0

        print(f"Training on device: {self.device}")
        print(f"Model params: {sum(p.numel() for p in self.frame_generator.parameters()):,}")
        print()

        try:
            while self.global_step < self.config.max_train_steps:
                # Get next batch (restart dataloader if exhausted)
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    batch = next(data_iter)

                loss = self.train_step(batch)
                micro_batch_count += 1

                # Log every optimizer step
                if self.global_step > 0 and self.accumulation_count == 0:
                    elapsed = time.time() - step_start
                    step_start = time.time()
                    lr = self.scheduler.get_last_lr()[0]
                    print(
                        f"Step {self.global_step}/{self.config.max_train_steps} | "
                        f"Loss: {loss:.4f} | LR: {lr:.2e} | "
                        f"Time: {elapsed:.1f}s"
                    )

                # Checkpointing
                if self.global_step > 0 and self.global_step % self.config.checkpoint_interval == 0:
                    self._save_checkpoint()

        except KeyboardInterrupt:
            print(f"\n\nInterrupted at step {self.global_step}. Saving checkpoint...")

        # Save final checkpoint
        self._save_checkpoint()
        print(f"\nTraining complete. Final step: {self.global_step}")

        # Save final checkpoint
        self._save_checkpoint()
        print(f"\nTraining complete. Final step: {self.global_step}")

    def _save_checkpoint(self) -> None:
        """Save model checkpoint."""
        checkpoint_dir = self.config.output_dir / f"step_{self.global_step}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "global_step": self.global_step,
                "frame_generator_state": self.frame_generator.state_dict(),
                "action_encoder_state": self.action_encoder.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": self.scheduler.state_dict(),
                "scaler_state": self.scaler.state_dict() if self.scaler else None,
            },
            checkpoint_dir / "checkpoint.pt",
        )

    def _load_checkpoint(self, path: Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path / "checkpoint.pt", map_location=self.device, weights_only=False)

        self.global_step = checkpoint["global_step"]
        self.frame_generator.load_state_dict(checkpoint["frame_generator_state"])
        self.action_encoder.load_state_dict(checkpoint["action_encoder_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])

        if self.scaler and checkpoint.get("scaler_state"):
            self.scaler.load_state_dict(checkpoint["scaler_state"])
