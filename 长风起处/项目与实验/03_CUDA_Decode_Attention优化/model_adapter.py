"""Registered Transformers attention backends with conservative SDPA fallback."""
from collections import Counter

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

from attention import decode_attention


class DecodeBackend:
    """Replace only full-attention single-token inference; preserve mask semantics."""
    def __init__(self, strategy):
        self.strategy = strategy
        self.counts = Counter()

    def __call__(self, module, query, key, value, attention_mask,
                 dropout=0.0, scaling=None, **kwargs):
        reason = None
        if self.strategy == 'sdpa':
            reason = 'baseline_sdpa'
        elif module.training or dropout or query.requires_grad or key.requires_grad or value.requires_grad:
            reason = 'training'
        elif query.shape[2] != 1:
            reason = 'prefill'
        elif attention_mask is not None:
            reason = 'mask'
        elif kwargs.get('sliding_window') is not None or kwargs.get('position_bias') is not None or kwargs.get('softcap') is not None:
            reason = 'attention_variant'
        elif kwargs.get('output_attentions', False):
            reason = 'attention_weights'
        elif not (query.is_cuda and key.is_cuda and value.is_cuda and query.device == key.device == value.device
                  and query.dtype == key.dtype == value.dtype and query.dtype in [torch.float16, torch.float32]
                  and query.shape[0] == key.shape[0] == value.shape[0] and key.shape == value.shape
                  and 1 <= query.shape[0] <= 16 and 1 <= query.shape[1] <= 128
                  and 1 <= key.shape[1] <= query.shape[1] and query.shape[1] % key.shape[1] == 0
                  and query.shape[-1] == key.shape[-1] and query.shape[-1] in [64, 128, 256]
                  and 1 <= key.shape[2] <= 8192
                  and all(x.stride(-1) == 1 for x in [query, key, value])):
            reason = 'unsupported_shape'
        if reason is not None:
            self.counts[reason] += 1
            return sdpa_attention_forward(module, query, key, value, attention_mask,
                                          dropout=dropout, scaling=scaling, **kwargs)
        self.counts['custom_decode'] += 1
        output = decode_attention(query, key, value, strategy=self.strategy, scale=scaling)
        return output.transpose(1, 2).contiguous(), None


def register_backends():
    backends = {name: DecodeBackend(name) for name in ['sdpa', 'single', 'auto']}
    for name, function in backends.items():
        identifier = 'p3_' + name
        AttentionInterface.register(identifier, function)
        # Without this registry entry Transformers can silently skip mask creation.
        AttentionMaskInterface.register(identifier, sdpa_mask)
    return backends
