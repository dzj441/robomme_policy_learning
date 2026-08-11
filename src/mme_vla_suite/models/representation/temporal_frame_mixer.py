"""Lightweight temporal relation mixer for fixed-budget perceptual memory."""

import jax
import jax.numpy as jnp
from flax import nnx

from mme_vla_suite.models.representation.utils import kernel_init, kernel_init_out_proj


class TemporalFrameMixer(nnx.Module):
    """Contextualize frame summaries and inject the result into patch tokens.

    Baseline frame sampling exposes memory as independent spatial tokens.  This
    module first pools each frame, explicitly forms a visual/proprioceptive
    transition feature, and then relates the sampled frames with one compact
    attention block.  Its small-output initialization keeps the initial model
    close to the baseline while allowing order, identity motion, and progress
    signals to be learned during fine-tuning.
    """

    def __init__(
        self,
        *,
        width: int,
        num_heads: int,
        head_dim: int,
        mlp_dim: int,
        rngs: nnx.Rngs,
        dtype=jnp.float32,
    ):
        if width <= 0 or num_heads <= 0 or head_dim <= 0 or mlp_dim <= 0:
            raise ValueError("temporal mixer dimensions must be positive")
        self.width = width
        self.num_heads = num_heads
        self.head_dim = head_dim
        attention_width = num_heads * head_dim

        self.pre_norm = nnx.LayerNorm(width, rngs=rngs, dtype=dtype)
        self.delta_proj = nnx.Linear(
            width,
            width,
            rngs=rngs,
            dtype=dtype,
            kernel_init=kernel_init,
        )
        self.q_proj = nnx.Linear(
            width,
            attention_width,
            rngs=rngs,
            dtype=dtype,
            use_bias=False,
            kernel_init=kernel_init,
        )
        self.k_proj = nnx.Linear(
            width,
            attention_width,
            rngs=rngs,
            dtype=dtype,
            use_bias=False,
            kernel_init=kernel_init,
        )
        self.v_proj = nnx.Linear(
            width,
            attention_width,
            rngs=rngs,
            dtype=dtype,
            use_bias=False,
            kernel_init=kernel_init,
        )
        self.attn_out = nnx.Linear(
            attention_width,
            width,
            rngs=rngs,
            dtype=dtype,
            use_bias=False,
            kernel_init=kernel_init_out_proj,
        )
        self.post_norm = nnx.LayerNorm(width, rngs=rngs, dtype=dtype)
        self.mlp_in = nnx.Linear(
            width,
            mlp_dim,
            rngs=rngs,
            dtype=dtype,
            kernel_init=kernel_init,
        )
        self.mlp_out = nnx.Linear(
            mlp_dim,
            width,
            rngs=rngs,
            dtype=dtype,
            kernel_init=kernel_init_out_proj,
        )

    def __call__(self, tokens, token_mask, *, tokens_per_frame: int):
        if tokens_per_frame <= 0 or tokens.shape[1] % tokens_per_frame:
            raise ValueError(
                f"token length {tokens.shape[1]} is not divisible by "
                f"tokens_per_frame={tokens_per_frame}"
            )

        batch_size, token_count, width = tokens.shape
        if width != self.width:
            raise ValueError(f"expected token width {self.width}, got {width}")
        frame_count = token_count // tokens_per_frame
        spatial_tokens = tokens.reshape(
            batch_size, frame_count, tokens_per_frame, width
        )
        frame_tokens = jnp.mean(spatial_tokens, axis=2)

        if token_mask is None:
            frame_mask = jnp.ones((batch_size, frame_count), dtype=jnp.bool_)
        else:
            frame_mask = jnp.any(
                token_mask.reshape(batch_size, frame_count, tokens_per_frame),
                axis=-1,
            )

        previous = jnp.concatenate(
            [frame_tokens[:, :1], frame_tokens[:, :-1]], axis=1
        )
        frame_delta = frame_tokens - previous
        mixer_input = self.pre_norm(frame_tokens) + nnx.silu(
            self.delta_proj(frame_delta)
        )

        query = self.q_proj(mixer_input).reshape(
            batch_size, frame_count, self.num_heads, self.head_dim
        )
        key = self.k_proj(mixer_input).reshape(
            batch_size, frame_count, self.num_heads, self.head_dim
        )
        value = self.v_proj(mixer_input).reshape(
            batch_size, frame_count, self.num_heads, self.head_dim
        )
        query = jnp.transpose(query, (0, 2, 1, 3))
        key = jnp.transpose(key, (0, 2, 1, 3))
        value = jnp.transpose(value, (0, 2, 1, 3))

        logits = jnp.einsum(
            "bhfd,bhgd->bhfg",
            query,
            key,
            preferred_element_type=jnp.float32,
        ) * (self.head_dim**-0.5)
        logits = jnp.where(
            frame_mask[:, None, None, :],
            logits,
            jnp.finfo(jnp.float32).min,
        )
        weights = jax.nn.softmax(logits, axis=-1).astype(value.dtype)
        attended = jnp.einsum("bhfg,bhgd->bhfd", weights, value)
        attended = jnp.transpose(attended, (0, 2, 1, 3)).reshape(
            batch_size, frame_count, self.num_heads * self.head_dim
        )
        attention_update = self.attn_out(attended)

        mixed_frames = frame_tokens + attention_update
        feed_forward_update = self.mlp_out(
            nnx.silu(self.mlp_in(self.post_norm(mixed_frames)))
        )
        frame_update = (attention_update + feed_forward_update) * frame_mask[..., None]
        return (
            spatial_tokens + frame_update[:, :, None, :]
        ).reshape(batch_size, token_count, width)
