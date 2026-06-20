"""U-Net backbone with cross-attention for conditional frame generation.

Architecture:
- Encoder: progressively downsamples 256→128→64→32→16 via strided convolutions
- Each resolution level has num_res_blocks residual blocks
- At attention_resolutions (32, 16, 8), self-attention + cross-attention layers
- Decoder: mirrors encoder with skip connections
- Timestep conditioning via sinusoidal embedding + MLP
- Action conditioning via cross-attention at specified resolutions
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_models import ModelConfig


# --- Building Blocks ---


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal timestep embeddings.

    Args:
        timesteps: (B,) tensor of integer timesteps.
        dim: Embedding dimension.

    Returns:
        (B, dim) sinusoidal embedding.
    """
    half_dim = dim // 2
    emb_scale = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device, dtype=torch.float32) * -emb_scale)
    emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by MLP projection."""

    def __init__(self, model_channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.model_channels = model_channels
        self.mlp = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Embed timesteps.

        Args:
            timesteps: (B,) integer timesteps.

        Returns:
            (B, time_embed_dim) embedding.
        """
        emb = sinusoidal_embedding(timesteps, self.model_channels)
        return self.mlp(emb)


class ResBlock(nn.Module):
    """Residual block with timestep conditioning.

    Two conv layers with GroupNorm and SiLU activation.
    Timestep embedding is projected and added after the first conv.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_embed_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_embed_dim, out_channels)
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        if in_channels != out_channels:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip_conv = nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, C, H, W) input features.
            t_emb: (B, time_embed_dim) timestep embedding.

        Returns:
            (B, out_channels, H, W) output features.
        """
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        # Add timestep embedding
        t = F.silu(t_emb)
        t = self.time_proj(t)[:, :, None, None]
        h = h + t

        h = self.norm2(h)
        h = F.silu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return h + self.skip_conv(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention over spatial dimensions."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention over spatial positions.

        Args:
            x: (B, C, H, W) input.

        Returns:
            (B, C, H, W) output with residual connection.
        """
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H * W)

        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape for multi-head attention
        q = q.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        k = k.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)
        v = v.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)

        # Scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v)

        # Reshape back
        attn = attn.transpose(2, 3).contiguous().view(B, C, H * W)
        out = self.proj_out(attn)
        out = out.view(B, C, H, W)

        return x + out


class CrossAttention(nn.Module):
    """Multi-head cross-attention for action conditioning.

    Queries come from spatial features; keys/values from action embedding.
    """

    def __init__(self, channels: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(32, channels)
        self.q_proj = nn.Conv1d(channels, channels, 1)
        self.k_proj = nn.Linear(context_dim, channels)
        self.v_proj = nn.Linear(context_dim, channels)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Cross-attention with action embedding as context.

        Args:
            x: (B, C, H, W) spatial features.
            context: (B, context_dim) action embedding (treated as single token).

        Returns:
            (B, C, H, W) output with residual connection.
        """
        B, C, H, W = x.shape
        h = self.norm(x)
        h = h.view(B, C, H * W)

        q = self.q_proj(h)
        q = q.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)

        # Context as single key-value token: (B, 1, channels)
        k = self.k_proj(context).unsqueeze(1)  # (B, 1, C)
        v = self.v_proj(context).unsqueeze(1)  # (B, 1, C)

        k = k.view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, heads, 1, head_dim)
        v = v.view(B, 1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Scaled dot-product attention
        attn = F.scaled_dot_product_attention(q, k, v)

        # Reshape back
        attn = attn.transpose(2, 3).contiguous().view(B, C, H * W)
        out = self.proj_out(attn)
        out = out.view(B, C, H, W)

        return x + out


class Downsample(nn.Module):
    """Spatial downsampling via strided convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Spatial upsampling via nearest interpolation + convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


# --- U-Net Assembly ---


class UNet(nn.Module):
    """U-Net with cross-attention for conditional diffusion frame generation.

    Architecture:
        - Input conv: maps (in_channels + context_channels) → model_channels
        - Encoder: downsample path with ResBlocks + attention at specified resolutions
        - Middle: ResBlock + SelfAttention + CrossAttention + ResBlock
        - Decoder: upsample path with skip connections + ResBlocks + attention
        - Output: GroupNorm + SiLU + Conv → in_channels (noise prediction)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        time_embed_dim = config.model_channels * 4

        # --- Timestep embedding ---
        self.time_embed = TimestepEmbedding(config.model_channels, time_embed_dim)

        # --- Input convolution ---
        total_in_channels = config.in_channels + config.context_channels  # 3 + 12 = 15
        self.input_conv = nn.Conv2d(total_in_channels, config.model_channels, 3, padding=1)

        # --- Encoder ---
        self.encoder_blocks: nn.ModuleList = nn.ModuleList()
        self.encoder_downsamples: nn.ModuleList = nn.ModuleList()

        channels = config.model_channels
        current_resolution = config.image_size
        encoder_channels: List[int] = [channels]  # Track for skip connections

        for level, mult in enumerate(config.channel_mult):
            out_channels = config.model_channels * mult

            # Residual blocks at this level
            for _ in range(config.num_res_blocks):
                block_layers: List[nn.Module] = [
                    ResBlock(channels, out_channels, time_embed_dim, config.dropout)
                ]
                # Add attention if at attention resolution
                if current_resolution in config.attention_resolutions:
                    block_layers.append(SelfAttention(out_channels))
                    block_layers.append(CrossAttention(out_channels, config.action_embed_dim))

                self.encoder_blocks.append(nn.ModuleList(block_layers))
                channels = out_channels
                encoder_channels.append(channels)

            # Downsample (except at last level)
            if level < len(config.channel_mult) - 1:
                self.encoder_downsamples.append(Downsample(channels))
                encoder_channels.append(channels)
                current_resolution //= 2
            else:
                self.encoder_downsamples.append(nn.Identity())

        # --- Middle block ---
        self.middle_block = nn.ModuleList([
            ResBlock(channels, channels, time_embed_dim, config.dropout),
            SelfAttention(channels),
            CrossAttention(channels, config.action_embed_dim),
            ResBlock(channels, channels, time_embed_dim, config.dropout),
        ])

        # --- Decoder ---
        self.decoder_blocks: nn.ModuleList = nn.ModuleList()
        self.decoder_upsamples: nn.ModuleList = nn.ModuleList()

        for level, mult in reversed(list(enumerate(config.channel_mult))):
            out_channels = config.model_channels * mult

            # Residual blocks at this level (with skip connections → double input channels)
            for i in range(config.num_res_blocks + 1):
                skip_channels = encoder_channels.pop()
                block_layers_dec: List[nn.Module] = [
                    ResBlock(channels + skip_channels, out_channels, time_embed_dim, config.dropout)
                ]
                if current_resolution in config.attention_resolutions:
                    block_layers_dec.append(SelfAttention(out_channels))
                    block_layers_dec.append(CrossAttention(out_channels, config.action_embed_dim))

                self.decoder_blocks.append(nn.ModuleList(block_layers_dec))
                channels = out_channels

            # Upsample (except at first level)
            if level > 0:
                self.decoder_upsamples.append(Upsample(channels))
                current_resolution *= 2
            else:
                self.decoder_upsamples.append(nn.Identity())

        # --- Output ---
        self.out_norm = nn.GroupNorm(32, channels)
        self.out_conv = nn.Conv2d(channels, config.in_channels, 3, padding=1)

    def forward(
        self,
        noisy_frame: torch.Tensor,
        timestep: torch.Tensor,
        context_frames: torch.Tensor,
        action_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Predict noise for denoising step.

        Args:
            noisy_frame: (B, 3, 256, 256) noised target frame.
            timestep: (B,) diffusion timestep indices.
            context_frames: (B, 12, 256, 256) concatenated context frames.
            action_embedding: (B, action_embed_dim) encoded action.

        Returns:
            Predicted noise tensor (B, 3, 256, 256).
        """
        # Timestep embedding
        t_emb = self.time_embed(timestep)

        # Concatenate noisy frame with context frames as input
        x = torch.cat([noisy_frame, context_frames], dim=1)  # (B, 15, H, W)
        x = self.input_conv(x)

        # --- Encoder ---
        skip_connections: List[torch.Tensor] = [x]

        block_idx = 0
        for level in range(len(self.config.channel_mult)):
            for _ in range(self.config.num_res_blocks):
                layers = self.encoder_blocks[block_idx]
                # First layer is always ResBlock
                x = layers[0](x, t_emb)
                # Optional attention layers
                for layer in layers[1:]:
                    if isinstance(layer, CrossAttention):
                        x = layer(x, action_embedding)
                    else:
                        x = layer(x)
                skip_connections.append(x)
                block_idx += 1

            # Downsample
            ds = self.encoder_downsamples[level]
            if not isinstance(ds, nn.Identity):
                x = ds(x)
                skip_connections.append(x)

        # --- Middle ---
        x = self.middle_block[0](x, t_emb)  # ResBlock
        x = self.middle_block[1](x)          # SelfAttention
        x = self.middle_block[2](x, action_embedding)  # CrossAttention
        x = self.middle_block[3](x, t_emb)  # ResBlock

        # --- Decoder ---
        block_idx = 0
        for level_idx, (level, _) in enumerate(reversed(list(enumerate(self.config.channel_mult)))):
            for _ in range(self.config.num_res_blocks + 1):
                skip = skip_connections.pop()
                x = torch.cat([x, skip], dim=1)

                layers = self.decoder_blocks[block_idx]
                # First layer is always ResBlock
                x = layers[0](x, t_emb)
                # Optional attention layers
                for layer in layers[1:]:
                    if isinstance(layer, CrossAttention):
                        x = layer(x, action_embedding)
                    else:
                        x = layer(x)
                block_idx += 1

            # Upsample
            us = self.decoder_upsamples[level_idx]
            if not isinstance(us, nn.Identity):
                x = us(x)

        # --- Output ---
        x = self.out_norm(x)
        x = F.silu(x)
        x = self.out_conv(x)

        return x
