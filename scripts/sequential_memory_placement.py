"""Keep low-memory validation and AdamW arithmetic on CUDA with selected data staged in host RAM."""
from pathlib import Path
import hashlib
import subprocess
import torch

def module_sha256(method):
    names=["sequential_memory_placement.py","sequential_validation_offload.py","verify_sequential_memory_placement.py"]
    if method=="sft":
        names.extend(("sequential_gradient_staging.py","sequential_offloaded_adamw.py"))
    result={}
    for name in names:
        with Path(__file__).with_name(name).open("rb") as stream:
            result[name]=hashlib.file_digest(stream,"sha256").hexdigest()
    return result

def free():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=7).splitlines()[0])

def cap_gpu(minimum):
    initial=free()
    torch.cuda.init()
    cap=min(3000,initial-1000,free()-700)
    if cap<minimum:raise RuntimeError(f"Insufficient allocator ceiling {cap} MiB")
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    return initial,cap

def install(fit,method,stage,attempt):
    from scripts.sequential_validation_offload import offloaded_validation
    initial,cap=cap_gpu(1780 if method=="prompt" else 1930)
    native=fit.validation
    log={"mode":"native Windows with pinned storage outside active CUDA kernels","stage":stage,"method":method,"initial_free_mib":initial,"allocator_cap_mib":cap,"validation_dtype":"float32","validation_batch":16,"max_new_tokens":424,"validation":[]}
    def validate(model,processor,rows,dest,epoch):
        before={n:id(p) for n,p in model.named_parameters()}
        with offloaded_validation(model):
            result=native(model,processor,rows,dest,epoch)
        assert before=={n:id(p) for n,p in model.named_parameters()}
        log["validation"].append({"epoch":epoch,"seconds":result["validation_seconds"],"allocated_mib":torch.cuda.max_memory_allocated()/2**20,"reserved_mib":torch.cuda.max_memory_reserved()/2**20,"end_free_mib":free()})
        fit.write_json(attempt/"low_memory_execution.json",log)
        torch.cuda.empty_cache()
        return result
    fit.validation=validate
    if method=="sft":
        from scripts.sequential_gradient_staging import StagedOffloadedAdamW
        def build(ps,**kwargs):
            opt=StagedOffloadedAdamW(ps,**kwargs)
            fit.torch.nn.utils.clip_grad_norm_=opt.clip_grad_norm_
            return opt
        fit.torch.optim.AdamW=build

