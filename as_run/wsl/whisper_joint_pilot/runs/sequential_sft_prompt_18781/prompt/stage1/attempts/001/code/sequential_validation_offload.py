"""Keep the full GPU FP32 inference batch while moving dormant decoder weights and cached cross-attention keys/values to host."""
from contextlib import contextmanager
import torch


@contextmanager
def offloaded_validation(model):
    decoder=model.model.decoder
    handles=[]
    def move_decoder(device):
        # Preserve Parameter identities held by the training optimizer and the tied token/output embedding.
        with torch.inference_mode(False),torch.no_grad():
            for param in dict.fromkeys([*decoder.parameters(),*model.proj_out.parameters()]):
                if param.device.type!=device:
                    param.data=param.detach().to(device)
            for module in decoder.modules():
                for name,value in module._buffers.items():
                    if value is not None and value.device.type!=device:
                        module._buffers[name]=value.to(device)
    def before_encoder(module,args):
        move_decoder("cpu")
        torch.cuda.empty_cache()
    def after_encoder(module,args,out):
        torch.cuda.empty_cache()
        move_decoder("cuda")
    handles.append(model.model.encoder.register_forward_pre_hook(before_encoder))
    handles.append(model.model.encoder.register_forward_hook(after_encoder))
    def before_cross(module,args,kwargs):
        cache=kwargs.get("past_key_values")
        if cache is None or not cache.is_updated.get(module.layer_idx,False):
            return
        layer=cache.cross_attention_cache.layers[module.layer_idx]
        layer.keys=layer._host_keys.to("cuda",non_blocking=True)
        layer.values=layer._host_values.to("cuda",non_blocking=True)
    def after_cross(module,args,kwargs,out):
        cache=kwargs.get("past_key_values")
        if cache is None:
            return
        layer=cache.cross_attention_cache.layers[module.layer_idx]
        if not hasattr(layer,"_host_keys"):
            layer._host_keys=torch.empty_like(layer.keys,device="cpu",pin_memory=True)
            layer._host_values=torch.empty_like(layer.values,device="cpu",pin_memory=True)
            layer._host_keys.copy_(layer.keys,non_blocking=True)
            layer._host_values.copy_(layer.values,non_blocking=True)
        layer.keys=layer._host_keys
        layer.values=layer._host_values
    for block in decoder.layers:
        handles.append(block.encoder_attn.register_forward_pre_hook(before_cross,with_kwargs=True))
        handles.append(block.encoder_attn.register_forward_hook(after_cross,with_kwargs=True))
    try:
        yield
    finally:
        for hook in handles:
            hook.remove()
        move_decoder("cuda")
