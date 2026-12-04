"""Custom attention processor that captures cross-attention probability maps.

The default diffusers processor (``AttnProcessor2_0``) runs attention through the
fused ``F.scaled_dot_product_attention`` kernel, which computes and discards the
attention matrix inside a single CUDA call -- so there is nothing to hook. This
processor instead computes attention the "old" way (explicit softmax via
``attn.get_attention_scores``) so the matrix is materialized as a tensor we can keep.

Every forward pass appends one map of shape ``(batch * heads, h*w, 77)`` to
``self.attention_maps`` (moved to CPU to avoid filling VRAM across the denoising loop).
"""

import torch


class ExplainabilityAttnProcessor:
    def __init__(self):
        self.attention_maps = []

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
    ):
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        # Cross-attention: keys/values come from the text embeddings (encoder_hidden_states).
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Explicit softmax(QKᵀ/√d): THIS is the attention map we want to capture.
        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        self.attention_maps.append(attention_probs.detach().cpu())  # .cpu() keeps VRAM flat

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)  # linear projection
        hidden_states = attn.to_out[1](hidden_states)  # dropout

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states
