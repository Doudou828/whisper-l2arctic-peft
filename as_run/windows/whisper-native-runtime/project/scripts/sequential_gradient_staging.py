"""Accumulate selected large FP32 gradients in pinned CPU memory using the same CUDA additions and norm reduction."""
import torch
from torch.optim._functional import adamw
from scripts.sequential_offloaded_adamw import ChunkedOffloadedAdamW


class StagedOffloadedAdamW(ChunkedOffloadedAdamW):
    def __init__(self,params,lr,weight_decay=0,foreach=False,stage_ratio=.72,chunk_elements=1048576):
        if foreach:
            raise ValueError("The frozen full-FT baseline uses non-foreach AdamW")
        params=list(params)
        super().__init__(params,lr=lr,weight_decay=weight_decay,chunk_elements=chunk_elements)
        cut=stage_ratio*sum(p.numel() for p in params)
        self.staged={}
        self.dirty=set()
        self.scratch=torch.empty(chunk_elements,device=params[0].device,dtype=torch.float32)
        self.clip_coefficient=None
        self.hooks=[]
        self.original=params
        n=0
        for p in sorted(params,key=lambda p:-p.numel()):
            if n>=cut:break
            self.staged[p]=torch.empty(p.numel(),device="cpu",dtype=torch.float32,pin_memory=True)
            n+=p.numel()
            self.hooks.append(p.register_post_accumulate_grad_hook(self._stage))

    @torch.no_grad()
    def _stage(self,p):
        grad=p.grad
        if not grad.is_contiguous() or grad.dtype!=torch.float32:
            raise ValueError("This gradient staging path requires contiguous FP32 gradients")
        flat=grad.view(-1)
        host=self.staged[p]
        if p in self.dirty:
            for i in range(0,flat.numel(),self.chunk_elements):
                j=min(i+self.chunk_elements,flat.numel())
                buf=self.scratch[:j-i]
                buf.copy_(host[i:j],non_blocking=True)
                buf.add_(flat[i:j])
                host[i:j].copy_(buf,non_blocking=True)
        else:
            host.copy_(flat,non_blocking=True)
            self.dirty.add(p)
        p.grad=None

    @torch.no_grad()
    def clip_grad_norm_(self,params,max_norm,norm_type=2.,error_if_nonfinite=False,foreach=False):
        items=list(params)
        if any(p is not q for p,q in zip(items,self.original,strict=True)) or foreach or norm_type!=2.:
            raise ValueError("Unrecognized clip protocol")
        norms=[]
        for p in items:
            if p in self.dirty:
                gf=self.staged[p].to(p.device,non_blocking=True)
                norms.append(torch.linalg.vector_norm(gf,norm_type))
                del gf
            elif p.grad is not None:
                norms.append(torch.linalg.vector_norm(p.grad,norm_type))
        total=torch.linalg.vector_norm(torch.stack(norms),norm_type)
        scale=torch.clamp(max_norm/(total+1.e-6),max=1.)
        self.clip_coefficient=scale
        for p in items:
            if p.grad is not None:
                p.grad.mul_(scale)
        return total

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None or self.clip_coefficient is None:
            raise ValueError("Call clip_grad_norm_ before each staged step")
        for group in self.param_groups:
            device=group["params"][0].device
            m_buffer=torch.empty(self.chunk_elements,device=device)
            v_buffer=torch.empty_like(m_buffer)
            for p in group["params"]:
                if p not in self.dirty and p.grad is None:continue
                state=self.state[p]
                if not state:
                    state["step"]=0
                    state["exp_avg"]=torch.zeros(p.numel(),device="cpu",dtype=torch.float32,pin_memory=True)
                    state["exp_avg_sq"]=torch.zeros_like(state["exp_avg"],pin_memory=True)
                state["step"]+=1
                pf=p.view(-1)
                for i in range(0,p.numel(),self.chunk_elements):
                    j=min(i+self.chunk_elements,p.numel())
                    m,v=m_buffer[:j-i],v_buffer[:j-i]
                    mp=state["exp_avg"][i:j];vp=state["exp_avg_sq"][i:j]
                    m.copy_(mp,non_blocking=True);v.copy_(vp,non_blocking=True)
                    if p in self.dirty:
                        gf=self.scratch[:j-i]
                        gf.copy_(self.staged[p][i:j],non_blocking=True)
                        gf.mul_(self.clip_coefficient)
                    else:
                        gf=p.grad.view(-1)[i:j]
                    count=torch.tensor(float(state["step"]-1),device="cpu")
                    adamw([pf[i:j]],[gf],[m],[v],[],[count],foreach=False,amsgrad=False,beta1=group["betas"][0],beta2=group["betas"][1],
                          lr=group["lr"],weight_decay=group["weight_decay"],eps=group["eps"],maximize=False)
                    mp.copy_(m,non_blocking=True);vp.copy_(v,non_blocking=True)
            torch.cuda.synchronize(device)
        self.dirty.clear()
        self.clip_coefficient=None

