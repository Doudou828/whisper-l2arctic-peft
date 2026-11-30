"""Single-stream reusable host storage for Whisper's immutable cross-attention cache."""
from contextlib import contextmanager

import psutil


MIB = 2**20
MAX_LAYERS = 12
MAX_ELEMENTS = 32 * 1500 * 768
PINNED_LIMIT = 2 * 2 * MAX_LAYERS * MAX_ELEMENTS
HOST_RESERVE = 3500 * MIB


class PinnedBank:
    def __init__(self):
        self.buffers = {}
        self.bytes = 0

    def pair(self, layer_idx, keys, values):
        import torch
        if (not 0 <= layer_idx < MAX_LAYERS or keys.shape != values.shape or
                keys.dtype != torch.float16 or values.dtype != keys.dtype or keys.numel() > MAX_ELEMENTS
                or not keys.is_contiguous() or not values.is_contiguous()):
            raise ValueError("Unexpected Whisper FP16 cross-attention cache layout")
        if layer_idx not in self.buffers:
            size = 2 * MAX_ELEMENTS * keys.element_size()
            if self.bytes+size > PINNED_LIMIT or psutil.virtual_memory().available < HOST_RESERVE+size:
                raise RuntimeError("Insufficient physical host memory for pinned cross-attention cache")
            buffer = torch.empty((2, MAX_ELEMENTS), dtype=keys.dtype, device="cpu", pin_memory=True)
            if not buffer.is_pinned():
                raise RuntimeError("Could not allocate page-locked cross-attention cache")
            self.buffers[layer_idx] = buffer
            self.bytes += size
        buffer = self.buffers[layer_idx]
        return tuple(buffer[i, :original.numel()].view_as(original) for i, original in enumerate((keys, values)))

    def close(self):
        self.buffers.clear()
        self.bytes = 0


@contextmanager
def pinned_cross_cache(model, bank, torch):
    """Keep one batch's cache on host; reuse the last prefill layer as the only CUDA staging pair."""
    layers = model.model.decoder.layers
    if model.training or len(layers) != MAX_LAYERS:
        raise ValueError("Pinned path requires the frozen 12-layer eval-mode Whisper decoder")
    stream = torch.cuda.current_stream()
    host = {}
    owner = None
    slots = None
    handles = []
    traffic = {"prefills": 0, "restored_bytes": 0}

    def entry(attention, kwargs):
        nonlocal owner
        cache = kwargs.get("past_key_values")
        hidden = kwargs.get("hidden_states")
        if cache is None or hidden is None or not hasattr(cache, "cross_attention_cache"):
            return None
        if torch.cuda.current_stream(hidden.device) != stream:
            raise RuntimeError("Cross-attention moved to a different CUDA stream")
        if owner is None:
            owner = cache
        elif owner is not cache:
            raise RuntimeError("Multiple cache owners within a short-batch generation")
        index = attention.layer_idx
        entries = cache.cross_attention_cache.layers
        if index >= len(entries) or not getattr(entries[index], "is_initialized", False):
            return None
        return index, entries[index]

    def before(attention, args, kwargs):
        found = entry(attention, kwargs)
        if found is None:
            return
        index, layer = found
        if index not in host:
            return
        if slots is None or layer.keys is not host[index][0] or layer.values is not host[index][1]:
            raise RuntimeError("Immutable cross-cache or decoder prefill order changed")
        for target, source in zip(slots, host[index]):
            if target.shape != source.shape:
                raise RuntimeError("Whisper cache shape changed inside one short-batch generation")
            target.copy_(source, non_blocking=True)
            traffic["restored_bytes"] += source.numel()*source.element_size()
        layer.keys, layer.values = slots

    def after(attention, args, kwargs, output):
        nonlocal slots
        found = entry(attention, kwargs)
        if found is None:
            return
        index, layer = found
        if index not in host:
            pair = layer.keys, layer.values
            if any(t.device != stream.device for t in pair):
                raise RuntimeError("Unexpected prefill device")
            host[index] = bank.pair(index, *pair)
            for target, source in zip(host[index], pair):
                target.copy_(source, non_blocking=True)
            traffic["prefills"] += 1
            if index == MAX_LAYERS-1:
                if len(host) != MAX_LAYERS:
                    raise RuntimeError("Incomplete immutable cache prefill")
                slots = pair
        layer.keys, layer.values = host[index]

    try:
        for layer in layers:
            attention = layer.encoder_attn
            handles.append(attention.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(attention.register_forward_hook(after, with_kwargs=True))
        yield traffic
    finally:
        for handle in handles:
            handle.remove()
        # Host views can be reused by the next batch only after prior DMA and consumers finish.
        stream.synchronize()
        slots = owner = None
        host.clear()
