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
"""Packed-sequence version of the depthwise causal conv1d used in linear attention models."""

from collections.abc import Callable
from types import ModuleType

import torch
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache
from ...generation.continuous_batching import PagedAttentionCache
from ...generation.continuous_batching.compile_regions import _CacheHandle
from ...utils import is_torchdynamo_exporting, logging
from ..hub_kernels import lazy_load_kernel
from .utils import (
    P,
    R,
    get_initial_states,
    insert_states_into_packed_sequence,
    supports_packed_inference,
    write_states,
)


logger = logging.get_logger(__name__)

# The causal conv1d functions of the `mamba-ssm` kernel, loaded once from the Hub by `_load_causal_conv1d_kernel`
_CONV_KERNEL: ModuleType | None = None
_CONV_KERNEL_LOAD_TRIED = False


@torch._dynamo.allow_in_graph
def _load_causal_conv1d_kernel() -> None:
    """Loads the causal conv1d functions of the `mamba-ssm` kernel once into the `_CONV_KERNEL` module global. If they
    do not load, `_CONV_KERNEL` stays None and the PyTorch code of this file is used instead. Like the other hub kernel
    loaders, this is marked `@allow_in_graph` so that torch.compile does not trace the download, and returns None."""
    global _CONV_KERNEL, _CONV_KERNEL_LOAD_TRIED
    if _CONV_KERNEL_LOAD_TRIED:
        return
    _CONV_KERNEL_LOAD_TRIED = True
    kernel = lazy_load_kernel("mamba-ssm")
    conv_functions = getattr(kernel, "_causal_conv1d", None)
    if conv_functions is None or not hasattr(conv_functions, "causal_conv1d_update"):
        logger.warning_once(
            "Failed to load the causal conv1d functions of the `mamba-ssm` kernel: the PyTorch implementation of the "
            "packed conv1d will be used instead, which is slower."
        )
        return
    _CONV_KERNEL = conv_functions


def load_causal_conv1d_kernel(device: torch.device) -> ModuleType | None:
    """Returns the causal conv1d functions of the `mamba-ssm` kernel, loaded at the first call, or None if they do not
    support `device` or did not load."""
    if device.type != "cuda" or is_torchdynamo_exporting():
        return None
    _load_causal_conv1d_kernel()
    return _CONV_KERNEL


def packed_causal_conv1d_forward(
    conv1d: nn.Conv1d,
    hidden_states: torch.Tensor,
    cache: Cache | PagedAttentionCache | _CacheHandle | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Packed-sequence version of `causal_conv1d_forward`, with the same signature. The sequences are packed as a batch
    of one, of shape [1, conv_dim, num_tokens]. For caching, this function accepts either no cache, or a
    PagedAttentionCache with cache indices. The regular Cache is not supported because it does not plan for packed
    sequences. Without read and write indices, every sequence starts from a zeroed initial state and its next state is
    discarded.
    """
    # In a compile region of continuous batching, the cache is a handle that only an op can use
    if isinstance(cache, _CacheHandle):
        out = torch.ops.transformers.cb_packed_causal_conv1d(
            cache.ref,
            kwargs["cb_layer_index"],
            hidden_states,
            conv1d.weight,
            conv1d.bias,
            activation,
            state_idx,
            kwargs["cu_seq_lens_q"],
            kwargs["max_length_q"],
            kwargs["read_index"],
            kwargs["write_index"],
        )
        return out.transpose(1, 2)
    return packed_causal_conv1d(
        hidden_states, conv1d.weight, conv1d.bias, cache, layer_idx, activation, state_idx, **kwargs
    )


def packed_causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cache: Cache | PagedAttentionCache | None,
    layer_idx: int,
    activation: str | None = None,
    state_idx: int = 0,
    **kwargs,
) -> torch.Tensor:
    """Same as `packed_causal_conv1d_forward`, with the weight and bias of the conv instead of the conv module."""
    max_length_q = kwargs.get("max_length_q", 0)
    cu_seq_lens_q = kwargs.get("cu_seq_lens_q")
    if cu_seq_lens_q is None:
        raise ValueError("`cu_seq_lens_q` is required for packed-sequence convolution.")
    conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx, kwargs=kwargs) if cache is not None else None

    # If some prompts have more than one token, use the varlen path
    if max_length_q != 1:
        out = conv1d_and_update_varlen(
            hidden_states[0],
            weight.squeeze(1),
            bias,
            conv_state,
            cu_seq_lens_q,
            read_index=kwargs.get("read_index"),
            write_index=kwargs.get("write_index"),
            activation=activation,
        )

    # Otherwise, use the decode path
    else:
        out = conv1d_and_update_decode(
            hidden_states[0],
            weight.squeeze(1),
            bias,
            conv_state,
            read_index=kwargs.get("read_index"),
            write_index=kwargs.get("write_index"),
            activation=activation,
        )
    return out[None]


def conv1d_and_update_varlen(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    cu_seq_lens_q: torch.Tensor,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
    activation: str | None = None,
) -> torch.Tensor:
    """Depthwise causal conv1d over packed sequences, with per-sequence conv states that are updated in place.

    Args:
        hidden_states: Packed inputs of shape [conv_dim, num_tokens]. Tokens past `cu_seq_lens_q[-1]` are padding.
        weight: Conv weight of shape [conv_dim, kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            kernel_size tokens at a time, state_len = kernel_size - 1. `None` for no cache: every sequence
            starts from a zeroed initial state and its next state is discarded.
        cu_seq_lens_q: Cumulative sequence lengths, shape [batch_size + 1].
        read_index: Index of the cached state each sequence starts from, shape [batch_size]. A sequence with no past
            reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the conv
            states have already been read.
        write_index: Index at which the next state of each sequence is written, shape [batch_size]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_tokens], in the dtype of `hidden_states`.
    """
    conv_dim = hidden_states.shape[0]
    kernel_size = weight.shape[-1]
    state_len = kernel_size - 1
    batch_size = cu_seq_lens_q.shape[0] - 1

    dtype, device = hidden_states.dtype, hidden_states.device

    # Retrieve the initial states to use
    old_states_shape = (batch_size, conv_dim, state_len)
    old_states = get_initial_states(hidden_states, conv_state, old_states_shape, read_index)

    # Insert the initial states before each sequence in a token-major packed stream, so that every token has a valid
    # convolution window: [num_rows, conv_dim]
    packed_states, token_idx, packed_cu_seq_lens = insert_states_into_packed_sequence(
        hidden_states.transpose(0, 1), old_states.transpose(1, 2), cu_seq_lens_q, state_len=state_len
    )

    # If there is a cache, write the new states: the last state_len rows of each sequence in the packed stream. They
    # are written in the layout of the cache, because otherwise torch.compile would copy the whole cache.
    if conv_state is not None and write_index is not None:
        state_positions = torch.arange(state_len, device=device)
        new_states = packed_states[packed_cu_seq_lens[1:, None] - state_len + state_positions]
        write_states(conv_state, write_index.long(), new_states.transpose(1, 2))

    # With the kernel, convolve the whole packed stream at once. Each row gets the index of its sequence, so that no
    # conv window spans two sequences. Row r of the output is the conv of the packed rows r - state_len to r.
    conv_kernel = load_causal_conv1d_kernel(device)
    if conv_kernel is not None and activation in (None, "silu", "swish") and weight.dtype == dtype:
        rows = torch.arange(packed_states.shape[0], device=device, dtype=packed_cu_seq_lens.dtype)
        seq_idx = torch.searchsorted(packed_cu_seq_lens[1:], rows, right=True).to(torch.int32)
        output = conv_kernel.causal_conv1d_fn(
            packed_states.transpose(0, 1)[None], weight, bias, seq_idx=seq_idx[None], activation=activation
        )
        return output[0].transpose(0, 1)[token_idx].transpose(0, 1)

    # Otherwise, convolve the whole packed stream in fp32. Row i of the output is the conv of the packed rows i to
    # i + state_len.
    packed_states = packed_states.float()
    weight = weight.transpose(0, 1).float()  # [kernel_size, conv_dim]
    num_rows = packed_states.shape[0]

    # Initialize the output with the last (token * weight) product, plus bias if there is one
    if bias is not None:
        output = torch.addcmul(bias.float(), packed_states[state_len:], weight[-1])
    else:
        output = packed_states[state_len:] * weight[-1]

    # Add the remaining (token * weight) products one by one, from right to left
    for i in range(1, kernel_size):
        output.addcmul_(packed_states[state_len - i : num_rows - i], weight[-(i + 1)])

    # Only keep the outputs of the input tokens
    output = output[token_idx - state_len]
    # Apply the activation if needed
    output = ACT2FN[activation](output) if activation is not None else output

    return output.transpose(0, 1).to(dtype)


def conv1d_and_update_decode(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_state: torch.Tensor | None,
    read_index: torch.Tensor | None,
    write_index: torch.Tensor | None,
    activation: str | None = None,
) -> torch.Tensor:
    """Depthwise causal conv1d over packed sequences of only one token, with per-sequence conv states that are updated
    in place.

    Args:
        hidden_states: Inputs of shape [conv_dim, num_sequences], one token per sequence.
        weight: Conv weight of shape [conv_dim, kernel_size].
        bias: Optional conv bias of shape [conv_dim].
        conv_state: Cache of shape [cache_size, conv_dim, state_len], updated in place. Since the conv only sees
            kernel_size tokens at a time, state_len = kernel_size - 1. `None` for no cache: every sequence
            starts from a zeroed initial state and its next state is discarded.
        read_index: Index of the cached state each sequence starts from, shape [num_sequences]. A sequence with no
            past reads a zero-filled state. Only used with a `conv_state`. If no read index is passed, we assume the
            conv states have already been read.
        write_index: Index at which the next state of each sequence is written, shape [num_sequences]. Only used with
            a `conv_state`.
        activation: Name of the activation applied to the output or `None` for no activation.

    Returns:
        The output of shape [conv_dim, num_sequences], in the dtype of `hidden_states`.
    """
    conv_dim, num_sequences = hidden_states.shape
    state_len = weight.shape[-1] - 1

    # Retrieve the initial states to use
    old_states_shape = (num_sequences, conv_dim, state_len)
    old_states = get_initial_states(hidden_states, conv_state, old_states_shape, read_index)

    # With the kernel, the new token is shifted into the states in place, and the conv of the full window is returned.
    # The states must have been gathered or created above, so that the kernel does not modify the cache directly.
    conv_kernel = load_causal_conv1d_kernel(hidden_states.device)
    kernel_compatible = (
        activation in (None, "silu", "swish") and weight.dtype == old_states.dtype == hidden_states.dtype
    )
    if conv_kernel is not None and kernel_compatible and old_states is not conv_state:
        out = conv_kernel.causal_conv1d_update(
            hidden_states.transpose(0, 1).contiguous(), old_states, weight, bias, activation=activation
        )
        if conv_state is not None and write_index is not None:
            write_states(conv_state, write_index.long(), old_states)
        return out.transpose(0, 1)

    # Append the new token: [num_sequences, conv_dim, kernel_size]
    all_states = torch.cat([old_states, hidden_states.transpose(0, 1)[:, :, None].to(old_states.dtype)], dim=-1)

    # If needed, write the new states back to the cache
    if conv_state is not None and write_index is not None:
        write_states(conv_state, write_index.long(), all_states[:, :, 1:])

    # Perform the convolution in the weight dtype (fp32 accumulation), then apply the activation if needed
    out = nn.functional.conv1d(all_states.to(weight.dtype), weight[:, None], bias, groups=conv_dim)[:, :, 0]
    out = ACT2FN[activation](out) if activation is not None else out

    return out.transpose(0, 1).to(hidden_states.dtype)


def supports_packed_inference_conv1d(func: Callable[P, R]) -> Callable[P, R]:
    """Decorator for `causal_conv1d_forward`. In eval mode, if `cu_seq_lens_q` is in the kwargs, the call is re-routed
    to `packed_causal_conv1d_forward`. Otherwise, the decorated function is called as is."""
    return supports_packed_inference(packed_causal_conv1d_forward)(func)
