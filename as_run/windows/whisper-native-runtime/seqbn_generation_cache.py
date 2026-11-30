"""Offload immutable cross-attention keys and values for physical-32 greedy validation."""
from contextlib import contextmanager
import weakref


@contextmanager
def offload_validation_cross_cache(model, minimum_batch=32):
    host = weakref.WeakKeyDictionary()
    handles = []
    traffic = {"prefills":0,"restored_bytes":0}
    def layer_entry(attention, kwargs):
        if model.training or kwargs.get("hidden_states") is None or kwargs["hidden_states"].shape[0] < minimum_batch:
            return None
        cache = kwargs.get("past_key_values")
        if cache is None or not hasattr(cache, "cross_attention_cache"):
            return None
        layers = cache.cross_attention_cache.layers
        idx = attention.layer_idx
        if idx >= len(layers) or not getattr(layers[idx], "is_initialized", False):
            return None
        return cache,idx,layers[idx]
    def before(attention, args, kwargs):
        entry = layer_entry(attention, kwargs)
        if entry:
            _,_,layer = entry
            if layer.keys.device.type == "cpu":
                dev = kwargs["hidden_states"].device
                layer.keys = layer.keys.to(dev)
                layer.values = layer.values.to(dev)
                traffic["restored_bytes"] += sum(t.numel()*t.element_size() for t in (layer.keys,layer.values))
    def after(attention, args, kwargs, output):
        entry = layer_entry(attention, kwargs)
        if entry:
            cache,idx,layer = entry
            saved = host.setdefault(cache,{})
            if idx not in saved:
                saved[idx] = (layer.keys.detach().cpu(),layer.values.detach().cpu())
                traffic["prefills"] += 1
            layer.keys,layer.values = saved[idx]
    try:
        for layer in model.model.decoder.layers:
            attn = layer.encoder_attn
            handles.append(attn.register_forward_pre_hook(before,with_kwargs=True))
            handles.append(attn.register_forward_hook(after,with_kwargs=True))
        yield traffic
    finally:
        for handle in handles:handle.remove()
