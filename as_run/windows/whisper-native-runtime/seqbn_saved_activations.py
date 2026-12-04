"""Move large contiguous saved Whisper activations to host without changing their bits."""
from contextlib import contextmanager


@contextmanager
def offload_saved_activations(model):
    import torch
    parameter_storage = {p.untyped_storage().data_ptr() for p in model.parameters()}
    overhead = dict(saved_bytes=0, restored_bytes=0)
    def pack(tensor):
        if (tensor.device.type == "cuda" and tensor.layout == torch.strided and tensor.is_contiguous()
                and tensor.numel() * tensor.element_size() >= 8 * 1024**2
                and tensor.ndim >= 2 and tensor.untyped_storage().data_ptr() not in parameter_storage
                and (tensor.ndim >= 3 or tensor.shape[0] % 1500 == 0)):
            overhead["saved_bytes"] += tensor.numel() * tensor.element_size()
            return tensor.device,tensor.detach().to("cpu",copy=True)
        return tensor.detach()
    def unpack(value):
        if isinstance(value,tuple):
            device,cpu_tensor = value
            overhead["restored_bytes"] += cpu_tensor.numel() * cpu_tensor.element_size()
            return cpu_tensor.to(device)
        return value
    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
        yield overhead
