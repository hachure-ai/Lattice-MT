"""AttnRes ICL over H plus per-row H/target interaction."""

from __future__ import annotations

from typing import Union

import torch
from torch import Tensor, nn

from lattice_mt._model.layers import MultiheadAttentionBlock
from lattice_mt._model.kv_cache import KVCache, KVCacheEntry
from lattice_mt._model_attn_res.attn_res import empty_block_residual
from lattice_mt._model_attn_res.encoders import AttnResEncoder


class MultiOutputICLearning(nn.Module):
    """Shared cross-row ICL and within-row interactions among target tokens."""

    def __init__(
        self,
        *,
        max_classes: int,
        num_quantiles: int,
        d_model: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        activation: str | callable,
        norm_first: bool,
        bias_free_ln: bool,
        ssmax: Union[bool, str],
        zero_init: bool,
        attn_res_block_size: int,
        attn_res_softmax: bool,
        ffn_impl: str,
        sandwich_post_norm: bool,
        qk_norm: bool,
    ) -> None:
        super().__init__()
        self.cross_row = AttnResEncoder(
            num_blocks=num_blocks,
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
            bias_free_ln=bias_free_ln,
            ssmax=ssmax,
            zero_init=zero_init,
            attn_res_block_size=attn_res_block_size,
            attn_res_softmax=attn_res_softmax,
            ffn_impl=ffn_impl,
            sandwich_post_norm=sandwich_post_norm,
            qk_norm=qk_norm,
        )
        self.local_blocks = nn.ModuleList(
            [
                MultiheadAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    norm_first=norm_first,
                    bias_free_ln=bias_free_ln,
                    ssmax=False,
                    zero_init=zero_init,
                    ffn_impl=ffn_impl,
                    sandwich_post_norm=sandwich_post_norm,
                    qk_norm=qk_norm,
                )
                for _ in range(num_blocks)
            ]
        )
        self.target_ln = nn.LayerNorm(d_model, bias=not bias_free_ln) if norm_first else nn.Identity()
        self.class_decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, max_classes)
        )
        self.regression_decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, num_quantiles)
        )

    @staticmethod
    def _local_pass(
        block: nn.Module, H: Tensor, Z: Tensor, target_mask: Tensor, *, unpadded: bool = False,
        fp16_ffn: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Update the shared row state and target tokens inside each row."""
        bus = H.unsqueeze(2)
        B, N, bus_count, width = bus.shape
        target_count = Z.shape[2]
        tokens = torch.cat((bus, Z), dim=2).reshape(B * N, bus_count + target_count, width)
        padding = None
        if not unpadded:
            padding = torch.cat(
                (
                    torch.zeros(B, bus_count, dtype=torch.bool, device=H.device),
                    ~target_mask,
                ),
                dim=-1,
            )
            padding = padding[:, None, :].expand(B, N, bus_count + target_count).reshape(
                B * N, bus_count + target_count
            )
        tokens = block(tokens, key_padding_mask=padding, rope=None, fp16_ffn=fp16_ffn)
        tokens = tokens.reshape(B, N, bus_count + target_count, width)
        bus_out = tokens[:, :, 0]
        return bus_out, tokens[:, :, bus_count:].masked_fill(
            ~target_mask[:, None, :, None], 0.0
        )

    def _cross_row_pass(
        self, layer_idx: int, prefix_sum: Tensor, block_residual: Tensor, train_size: int
    ) -> tuple[Tensor, Tensor]:
        """Run one shared cross-row layer over the row states."""
        prefix_sum, block_residual, _, _ = self.cross_row._forward_layer(
            self.cross_row.blocks[layer_idx],
            layer_idx,
            prefix_sum,
            block_residual,
            train_size=train_size,
        )
        return prefix_sum, block_residual

    def _layer(
        self,
        layer_idx: int,
        prefix_sum: Tensor,
        block_residual: Tensor,
        Z: Tensor,
        target_mask: Tensor,
        train_size: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        prefix_sum, block_residual = self._cross_row_pass(
            layer_idx, prefix_sum, block_residual, train_size
        )
        prefix_sum, Z = self._local_pass(
            self.local_blocks[layer_idx], prefix_sum, Z, target_mask
        )
        return prefix_sum, block_residual, Z

    def forward(
        self, H: Tensor, Z: Tensor, target_mask: Tensor, train_size: int
    ) -> dict[str, Tensor]:
        prefix_sum = H
        block_residual = empty_block_residual(H)
        for layer_idx in range(len(self.cross_row.blocks)):
            prefix_sum, block_residual, Z = self._layer(
                layer_idx, prefix_sum, block_residual, Z, target_mask, train_size
            )

        Z = self.target_ln(Z)
        query_targets = Z[:, train_size:]
        return {
            "classification_logits": self.class_decoder(query_targets),
            "regression_quantiles": self.regression_decoder(query_targets),
        }

    def _support_kv(self, block, prefix_sum: Tensor, block_residual: Tensor) -> KVCacheEntry:
        """Project the last layer's normalized support input, as in _forward_layer."""
        if block.self_attention_res is not None:
            prefix_sum = block.self_attention_res(prefix_sum, block_residual)
        x = block.norm1(prefix_sum)
        attn = block.attn
        width = attn.embed_dim
        bias = attn.in_proj_bias[width:] if attn.in_proj_bias is not None else None
        kv = nn.functional.linear(x, attn.in_proj_weight[width:], bias)
        heads = (attn.num_heads, width // attn.num_heads)
        k, v = (t.contiguous().unflatten(-1, heads).transpose(-3, -2) for t in kv.chunk(2, dim=-1))
        if self.cross_row.rope is not None:
            k = self.cross_row.rope.rotate_queries_or_keys(k)
        if attn.k_norm is not None:
            k = attn.k_norm(k)
        return KVCacheEntry(key=k, value=v)

    def regression_mean(self, targets: Tensor) -> Tensor:
        """Mean over the output axis of the affine quantile head, before decoding."""
        hidden, activation, output = self.regression_decoder
        weight = output.weight.mean(dim=0, keepdim=True)
        bias = output.bias.mean().reshape(1) if output.bias is not None else None
        return nn.functional.linear(activation(hidden(targets)), weight, bias)

    def forward_with_cache(
        self,
        H: Tensor,
        Z: Tensor,
        target_mask: Tensor,
        icl_cache: KVCache,
        train_size: int | None = None,
        *,
        use_cache: bool = False,
        store_cache: bool = True,
        cache_only: bool = False,
        unpadded: bool = False,
        mixed_precision: bool = False,
    ) -> Tensor | None:
        """Alternate cached cross-row attention with within-row target interaction."""
        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True.")
        if store_cache and train_size is None:
            raise ValueError("train_size is required when storing an ICL cache.")
        if cache_only and (not store_cache or train_size != H.size(1)):
            raise ValueError("cache_only requires a support-only cache build.")

        prefix_sum = H
        block_residual = empty_block_residual(H)

        for layer_idx, block in enumerate(self.cross_row.blocks):
            if cache_only and layer_idx == len(self.cross_row.blocks) - 1:
                # No later support layer consumes the attention or local outputs.
                kv = self._support_kv(block, prefix_sum, block_residual)
                if mixed_precision:
                    kv = KVCacheEntry(key=kv.key.half(), value=kv.value.half())
                icl_cache.kv[layer_idx] = kv
                return None
            cached_kv = icl_cache.kv[layer_idx] if use_cache else None
            prefix_sum, block_residual, key_projection, value_projection = (
                self.cross_row._forward_layer(
                    block,
                    layer_idx,
                    prefix_sum,
                    block_residual,
                    train_size=train_size if store_cache else None,
                    cached_kv=cached_kv,
                    need_kv=store_cache,
                    fp16_attention=mixed_precision,
                )
            )
            if store_cache:
                icl_cache.kv[layer_idx] = KVCacheEntry(
                    key=key_projection, value=value_projection
                )

            prefix_sum, Z = self._local_pass(
                self.local_blocks[layer_idx], prefix_sum, Z, target_mask,
                unpadded=unpadded, fp16_ffn=mixed_precision,
            )

        return self.target_ln(Z)
