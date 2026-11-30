"""Demand exact native CUDA FP32 AdamW parameter, gradient and two-moment parity before considering offload."""
import fcntl
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.sequential_offloaded_adamw import ChunkedOffloadedAdamW


def check():
    root=ROOT/"runs/sequential_sft_prompt_18781/lowmem_probe"
    root.mkdir(exist_ok=True)
    with Path("/tmp/whisper_18781_gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.cuda.init()
        torch.cuda.set_per_process_memory_fraction((180*1024**2)/torch.cuda.get_device_properties(0).total_memory)
        torch.manual_seed(18781)
        native=[torch.nn.Parameter(torch.randn(sh,device="cuda")) for sh in [(768,768),(8,768),(2049,1501),(3,),()]]
        offload=[torch.nn.Parameter(p.detach().clone()) for p in native]
        reference=torch.optim.AdamW(native,lr=1e-5,weight_decay=0,foreach=False)
        candidate=ChunkedOffloadedAdamW(offload,lr=1e-5,chunk_elements=131072)
        statuses=[]
        for step in range(4):
            lr=(step+1)*1e-5/50
            reference.param_groups[0]["lr"]=candidate.param_groups[0]["lr"]=lr
            for p,q in zip(native,offload):
                p.grad=torch.randn_like(p);q.grad=p.grad.clone()
            g1=torch.nn.utils.clip_grad_norm_(native,1.,foreach=False)
            g2=torch.nn.utils.clip_grad_norm_(offload,1.,foreach=False)
            assert torch.equal(g1,g2)
            reference.step();candidate.step()
            for p,q in zip(native,offload):
                assert torch.equal(p,q)
                for key in ("exp_avg","exp_avg_sq"):
                    assert torch.equal(reference.state[p][key].cpu().view(-1),candidate.state[q][key])
                assert reference.state[p]["step"].item()==candidate.state[q]["step"]
            statuses.append({"step":step+1,"lr":lr,"gradient_norm":float(g1),"bitwise_equal_parameters_and_both_moments":True})
        (root/"adamw_parity.json").write_text(json.dumps({"status":"pass","params":sum(p.numel() for p in native),"steps":statuses},indent=2)+"\n")
        print("Exact CUDA optimizer parity",statuses,flush=True)

if __name__=="__main__":check()

