import flax.nnx as nnx
import jax.numpy as jnp


import openpi.shared.array_typing as at
from mme_vla_suite.models.representation.mem_encoder import FeatureEncoder
from mme_vla_suite.models.representation.temporal_frame_mixer import TemporalFrameMixer


class PerceptualMemory(nnx.Module):
    def __init__(self, config, rngs: nnx.Rngs, dtype: at.DTypeLike = jnp.float32):
        self.config = config
        self.dtype = dtype

        self.mem_type = config.perceptual_memory.type

        self.feature_encoder = FeatureEncoder(
            rngs=rngs,
            dtype=dtype,
            image_input_dim=self.config.memory_feature.img.input_dim,
            pos_input_dim=self.config.memory_feature.pos.input_dim,
            state_input_dim=self.config.memory_feature.state.input_dim,
            pos_output_dim=self.config.memory_feature.pos.hidden_dim,
            state_output_dim=self.config.memory_feature.state.hidden_dim,
            ouput_dim_for_recur=None,
            output_dim_for_percep=self.config.memory_token_dim,
            use_pos_emb=self.config.use_pos_emb,
            use_state_emb=self.config.use_state_emb,
        )
        temporal_config = self.config.perceptual_memory.get("temporal_mixer")
        if temporal_config is not None and temporal_config.get("enabled", False):
            self.temporal_mixer = TemporalFrameMixer(
                width=self.config.memory_token_dim,
                num_heads=temporal_config.get("num_heads", 8),
                head_dim=temporal_config.get("head_dim", 64),
                mlp_dim=temporal_config.get("mlp_dim", 2048),
                rngs=rngs,
                dtype=dtype,
            )
        else:
            self.temporal_mixer = None

    def __call__(
        self,
        static_image_emb: at.Float[at.Array, "b l d1"],
        static_pos_emb: at.Float[at.Array, "b l d2"],
        static_state_emb: at.Float[at.Array, "b l d3"],
        static_mask: at.Bool[at.Array, "b l"] | None = None,
    ):
        # get memory tokens using feature encoder
        assert static_image_emb.shape[1] == self.config.budget

        hidden_states = self.feature_encoder.encode_perceptual_memory(
            static_image_emb, static_pos_emb, static_state_emb
        )

        if self.temporal_mixer is not None:
            hidden_states = self.temporal_mixer(
                hidden_states,
                static_mask,
                tokens_per_frame=self.config.token_per_image * self.config.num_views,
            )

        return hidden_states, None, None
