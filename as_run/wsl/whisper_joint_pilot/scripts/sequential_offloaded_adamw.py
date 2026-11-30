"""Run native non-foreach AdamW kernels while keeping the persistent FP32 moments in pinned host memory."""
from pathlib import Path
import torch
from torch.optim._functional import adamw


class ChunkedOffloadedAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay=0.0, chunk_elements=1048576):
        super().__init__(params, dict(lr=lr,weight_decay=weight_decay,betas=(.9,.999),eps=1e-8))
        self.chunk_elements=chunk_elements

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("This optimizer expects an explicitly computed gradient")
        for group in self.param_groups:
            p0=group["params"][0]
            buffers=[torch.empty(self.chunk_elements,device=p0.device,dtype=torch.float32) for _ in range(2)]
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.dtype!=torch.float32 or not (param.is_contiguous() and param.grad.is_contiguous()):
                    raise ValueError("Expected contiguous FP32 tensors")
                state=self.state[param]
                if not state:
                    state["step"]=0
                    state["exp_avg"]=torch.zeros(param.numel(),device="cpu",dtype=torch.float32,pin_memory=True)
                    state["exp_avg_sq"]=torch.zeros_like(state["exp_avg"],pin_memory=True)
                state["step"]+=1
                pflat=param.view(-1)
                gflat=param.grad.view(-1)
                for i in range(0,pflat.numel(),self.chunk_elements):
                    n=min(self.chunk_elements,pflat.numel()-i)
                    m,v=[b[:n] for b in buffers]
                    m_cpu=state["exp_avg"][i:i+n]
                    v_cpu=state["exp_avg_sq"][i:i+n]
                    m.copy_(m_cpu,non_blocking=True)
                    v.copy_(v_cpu,non_blocking=True)
                    step=torch.tensor(float(state["step"]-1),device="cpu")
                    adamw([pflat[i:i+n]],[gflat[i:i+n]],[m],[v],[],[step],
                          foreach=False,amsgrad=False,beta1=group["betas"][0],beta2=group["betas"][1],
                          lr=group["lr"],weight_decay=group["weight_decay"],eps=group["eps"],maximize=False)
                    m_cpu.copy_(m,non_blocking=True)
                    v_cpu.copy_(v,non_blocking=True)
            torch.cuda.synchronize(p0.device)

