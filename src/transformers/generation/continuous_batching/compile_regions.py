# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compile regions for continuous batching, with flash attention.

In a compiled CB forward with flash attention, each decoder layer runs in a compile region
(`torch.compiler.nested_compile_region`) that it shares with the other layers of the same kind. Each kind of layer is
traced and compiled once, instead of once per layer. Inside a region, the cache is replaced by a `_CacheHandle`, and
the cache is only read and written by the custom ops of this file. The ops get a reference to the cache that
torch.compile sees as an opaque object. That way, torch.compile never sees the in-place writes to the cache, which it
would otherwise turn into copies of the whole cache. For attention layers, a single op updates the cache and computes
the attention, because with a block table, the flash kernel writes the cache itself. MLA layers are the exception: they
expand their latents between the cache update and the attention, so an op updates their latents and returns all of
them, the expansion runs in the graph, and the flash attention op only computes the attention.

With other attention implementations, the layers run outside of any region, like without this file.
"""

import weakref

import torch
from torch import nn

from ...utils import is_torch_greater_or_equal
from ...utils.generic import is_flash_attention_requested
from .cache import PagedAttentionCache
from .cache_allocators import MLACacheAllocator


# Regions that take opaque objects as inputs need torch 2.13
_REGIONS_SUPPORTED = is_torch_greater_or_equal("2.13", accept_dev=True)

if _REGIONS_SUPPORTED:
    from torch._library.opaque_object import register_opaque_type
    from torch._opaque_base import OpaqueBase

    class _CacheRef(OpaqueBase):
        """Weak reference to a `PagedAttentionCache`, that the ops get as input. torch.compile sees it as an opaque
        object, so it never sees the cache tensors. The reference is weak so that the cache is freed when its session
        ends."""

        def __init__(self, cache: PagedAttentionCache) -> None:
            self._cache = weakref.ref(cache)

        def get(self) -> PagedAttentionCache:
            cache = self._cache()
            if cache is None:
                raise RuntimeError("The cache of this compile region was freed: its session has ended.")
            return cache


class _CacheHandle(nn.Module):
    """Replaces the cache inside a compile region. It is a module because a reused region only takes tensors, constants
    and modules as inputs."""

    def __init__(self, cache: PagedAttentionCache) -> None:
        super().__init__()
        self.ref = _CacheRef(cache)

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, kwargs: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Leaves the cache update to the flash attention op, which updates the cache and computes the attention. This
        only gives the op the reference to the cache, through the kwargs, and returns the new KV states as they are.
        MLA layers expand their latents before the attention, so their latents are updated right away by an op, which
        returns all the latents to expand."""
        kwargs["cb_cache_ref"] = self.ref
        if kwargs["cb_is_mla"]:
            return torch.ops.transformers.cb_update_latents(
                self.ref,
                kwargs["cb_layer_index"],
                key_states,
                value_states,
                kwargs["read_index"],
                kwargs["write_index"],
            )
        return key_states, value_states


# ------------------------------------------------------- OPS -------------------------------------------------------- #

# The ops write to the cache without declaring it, since torch.compile does not see the cache. They stay in the graph
# because their outputs are used. Their outputs are contiguous, like the ones of their fake implementations.

if _REGIONS_SUPPORTED:
    register_opaque_type(_CacheRef, typ="reference")

    @torch.library.custom_op("transformers::cb_flash_attention", mutates_args=())
    def _flash_attention(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qv: torch.Tensor | None,
        pad_value: bool,
        update_cache: bool,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_k: torch.Tensor,
        max_length_q: int,
        max_length_k: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
        block_table: torch.Tensor | None,
        attn_implementation: str,
        is_causal: bool,
        softmax_scale: float | None,
        sliding_window: int | None,
        softcap: float | None,
        s_aux: torch.Tensor | None,
    ) -> torch.Tensor:
        """Writes the new KV states of the layer to the cache and computes the attention, with tensors in the flash
        layout [1, num_tokens, num_heads, head_dim]. With a block table, the flash kernel writes the cache itself.
        Otherwise, the cache is written and read with the indices, and the values are padded after the read if
        needed. MLA layers, which already updated their latents, only compute the attention (`update_cache=False`)."""
        from ...integrations.flash_attention import _use_top_left_mask
        from ...modeling_flash_attention_utils import _flash_attention_forward

        layer_idx = int(layer_index)
        allocator = ref.get().layer_to_allocator[layer_idx]
        if not update_cache:
            cache_kwargs = {}
        elif block_table is not None:
            k_cache, v_cache = allocator.get_cache_for_block_table(layer_idx)
            cache_kwargs = {"block_table": block_table, "k_cache": k_cache, "v_cache": v_cache}
        else:
            key, value = allocator.update(key[0], value[0], layer_idx, read_index, write_index)
            key, value, cache_kwargs = key[None], value[None], {}
        if pad_value:
            value = torch.nn.functional.pad(value, [0, query.shape[-1] - value.shape[-1]])
        out = _flash_attention_forward(
            query,
            key,
            value,
            None,
            query_length=query.shape[1],
            is_causal=is_causal,
            softmax_scale=softmax_scale,
            sliding_window=sliding_window,
            use_top_left_mask=_use_top_left_mask,
            softcap=softcap,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_k=cu_seq_lens_k,
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            attn_implementation=attn_implementation,
            s_aux=s_aux,
            qv=qv,
            **cache_kwargs,
        )
        return out.contiguous()

    @_flash_attention.register_fake
    def _(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        qv: torch.Tensor | None,
        pad_value: bool,
        *args: object,
    ) -> torch.Tensor:
        return query.new_empty(*query.shape[:-1], query.shape[-1] if pad_value else value.shape[-1])

    @torch.library.custom_op("transformers::cb_update_latents", mutates_args=())
    def _update_latents(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        kv_latents: torch.Tensor,
        rotated_keys: torch.Tensor,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes the new latents of an MLA layer to the cache, and returns all the latents its attention reads, with
        the shape [1, 1, num_tokens, latent_dim]. MLA layers have no block table, so the cache is always written and
        read with the indices."""
        layer_idx = int(layer_index)
        allocator = ref.get().layer_to_allocator[layer_idx]
        new_latents = (kv_latents[0].transpose(0, 1), rotated_keys[0].transpose(0, 1))
        latents = allocator.update(*new_latents, layer_idx, read_index, write_index)
        # With nothing to read, the update returns the new latents, but an op cannot return its inputs
        if read_index.numel() == 0:
            return kv_latents.clone(), rotated_keys.clone()
        kv_latents, rotated_keys = (latent.transpose(0, 1)[None].contiguous() for latent in latents)
        return kv_latents, rotated_keys

    @_update_latents.register_fake
    def _(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        kv_latents: torch.Tensor,
        rotated_keys: torch.Tensor,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = read_index.shape[0] or kv_latents.shape[2]
        return (
            kv_latents.new_empty(1, 1, num_tokens, kv_latents.shape[-1]),
            rotated_keys.new_empty(1, 1, num_tokens, rotated_keys.shape[-1]),
        )

    @torch.library.custom_op("transformers::cb_packed_causal_conv1d", mutates_args=())
    def _packed_causal_conv1d(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        state_idx: int,
        cu_seq_lens_q: torch.Tensor,
        max_length_q: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the packed causal conv1d of the layer, which reads and writes its conv states in the cache. The
        output is returned as [1, num_tokens, conv_dim], which is how the conv lays it out in memory, so making it
        contiguous does not copy it."""
        from ...integrations.packed_linear_attention.conv1d import packed_causal_conv1d

        out = packed_causal_conv1d(
            hidden_states,
            weight,
            bias,
            ref.get(),
            int(layer_index),
            activation,
            state_idx,
            cu_seq_lens_q=cu_seq_lens_q,
            max_length_q=max_length_q,
            read_index=read_index,
            write_index=write_index,
        )
        return out.transpose(1, 2).contiguous()

    @_packed_causal_conv1d.register_fake
    def _(ref: _CacheRef, layer_index: torch.Tensor, hidden_states: torch.Tensor, *args: object) -> torch.Tensor:
        return hidden_states.new_empty(1, hidden_states.shape[2], hidden_states.shape[1])

    @torch.library.custom_op("transformers::cb_packed_gated_delta_rule", mutates_args=())
    def _packed_gated_delta_rule(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_idx: int,
        cu_seq_lens_q: torch.Tensor,
        cu_seq_lens_q_cpu: torch.Tensor | None,
        max_length_q: int,
        read_index: torch.Tensor,
        write_index: torch.Tensor,
    ) -> torch.Tensor:
        """Computes the packed gated delta rule of the layer, which reads and writes its recurrent states in the
        cache."""
        from ...integrations.packed_linear_attention.gated_delta_net import packed_gated_delta_rule_forward

        out = packed_gated_delta_rule_forward(
            query,
            key,
            value,
            g,
            beta,
            ref.get(),
            int(layer_index),
            state_idx,
            cu_seq_lens_q=cu_seq_lens_q,
            cu_seq_lens_q_cpu=cu_seq_lens_q_cpu,
            max_length_q=max_length_q,
            read_index=read_index,
            write_index=write_index,
        )
        return out.contiguous()

    @_packed_gated_delta_rule.register_fake
    def _(
        ref: _CacheRef,
        layer_index: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *args: object,
    ) -> torch.Tensor:
        return value.new_empty(value.shape)


# ----------------------------------------------------- REGIONS ------------------------------------------------------ #

_SCALARS = (bool, int, float, str, type(None))


def _structure(layer: nn.Module) -> tuple:
    """Returns what decides whether two decoder layers trace to the same graph: their module types, their scalar
    attributes, and the shapes and dtypes of their parameters. The layer index is left out, since the ops get it as an
    input."""
    items = []
    for name, module in layer.named_modules():
        attributes = tuple(
            sorted(
                (key, value)
                for key, value in vars(module).items()
                if not key.startswith("_")
                and key not in ("layer_idx", "training")
                and (
                    isinstance(value, _SCALARS)
                    or (isinstance(value, tuple) and all(isinstance(v, _SCALARS) for v in value))
                )
            )
        )
        items.append((name, type(module).__name__, attributes))
    items.extend((name, tuple(param.shape), param.dtype) for name, param in layer.named_parameters())
    return tuple(items)


def _prepare_compile_regions(model: nn.Module, cache: PagedAttentionCache) -> None:
    """Prepares the decoder layers of `model` to run in compile regions with `cache`, if the model uses flash
    attention. The cache gets a handle, which replaces it inside the regions. Each layer gets two attributes: its layer
    index as a CPU tensor, which the ops read, and `_cb_region`, a tuple with the id of its kind of layer, the index of
    its cache allocator, its layer type and whether it is an MLA layer. Two layers are of the same kind if they have
    the same structure and the same cache allocator. Layers whose submodules do not agree on a layer index are not
    prepared, so they run outside of any region."""
    if not _REGIONS_SUPPORTED or not is_flash_attention_requested(model.config):
        return
    from ...modeling_layers import GradientCheckpointingLayer  # circular import

    cache._handle = _CacheHandle(cache)
    for layer in model.modules():
        if not isinstance(layer, GradientCheckpointingLayer):
            continue
        indices = {m.layer_idx for m in layer.modules() if isinstance(getattr(m, "layer_idx", None), int)}
        if len(indices) != 1:
            continue
        layer_idx = indices.pop()
        allocator = cache.layer_to_allocator.get(layer_idx)
        if allocator is None:
            continue
        # On CPU, so that the ops can read it without a device sync. Registered again each time, in case it was moved.
        layer.register_buffer("_cb_layer_index", torch.tensor(layer_idx), persistent=False)
        kind = hash((_structure(layer), allocator.index))
        is_mla = isinstance(allocator, MLACacheAllocator)
        setattr(layer, "_cb_region", (kind, allocator.index, allocator.layer_type, is_mla))


def _layer_body(layer: nn.Module, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
    return layer.forward(hidden_states, **kwargs)


if _REGIONS_SUPPORTED:
    _layer_region = torch.compiler.nested_compile_region(
        _layer_body, reuse_hash_fn=lambda layer, *args, **kwargs: layer._cb_region[0]
    )


def _use_cb_region(layer: nn.Module, args: tuple, kwargs: dict) -> bool:
    """Returns whether a decoder layer call should run in its compile region. This is the case when the CB forward is
    being compiled, the cache has a handle, the layer was prepared, and the layer only gets the hidden states as
    positional argument. Inside the region, the layer is called again with `cb_layer_index` in its kwargs, which stops
    the recursion: that call runs normally."""
    return (
        torch.compiler.is_compiling()
        and hasattr(layer, "_cb_region")
        and len(args) == 1
        and "cb_layer_index" not in kwargs
        and getattr(kwargs.get("cache"), "_handle", None) is not None
    )


def _run_in_cb_region(layer: nn.Module, hidden_states: torch.Tensor, kwargs: dict) -> torch.Tensor:
    """Runs a decoder layer in its compile region. Before entering, this picks the read and write indices, the block
    table and the KV lengths of the layer's cache allocator, and replaces the cache by its handle."""
    _, allocator_index, layer_type, is_mla = layer._cb_region
    kwargs = kwargs | {
        "cache": kwargs["cache"]._handle,
        "cb_layer_index": layer._cb_layer_index,
        "cb_is_mla": is_mla,
        "read_index": kwargs["read_index"][allocator_index],
        "write_index": kwargs["write_index"][allocator_index],
    }
    if kwargs.get("block_table") is not None:
        kwargs["block_table"] = kwargs["block_table"][allocator_index]
    # Linear attention layers have no KV lengths. The KV lengths are cloned because they are a slice of the same tensor
    # as the query lengths, but the tensors a region gets cannot share memory.
    if layer_type in kwargs["cu_seq_lens_k"]:
        kwargs["cu_seq_lens_k"] = kwargs["cu_seq_lens_k"][layer_type].clone()
        kwargs["max_length_k"] = kwargs["max_length_k"][layer_type]
    return _layer_region(layer, hidden_states, **kwargs)
