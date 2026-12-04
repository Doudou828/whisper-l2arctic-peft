"""Check true multi-backward accumulations, post-clip global norms, CUDA updates, and pinned moments against native full FT."""
import fcntl
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.sequential_gradient_staging import StagedOffloadedAdamW

def check():
    root=ROOT/"runs/sequential_sft_prompt_18781/lowmem_probe"
    with Path("/tmp/whisper_18781_gpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        torch.cuda.init()
        cap=230
        torch.cuda.set_per_process_memory_fraction((cap*1024**2)/torch.cuda.get_device_properties(0).total_memory)
        torch.manual_seed(18781)
        native=[torch.nn.Parameter(torch.randn(sh,device="cuda")) for sh in [(768,768),(8,768),(2049,1501),(3,),()]]
        candidate=[torch.nn.Parameter(p.detach().clone()) for p in native]
        ref=torch.optim.AdamW(native,lr=1e-5,weight_decay=0,foreach=False)
        alt=StagedOffloadedAdamW(candidate,lr=1e-5,chunk_elements=131072,stage_ratio=.72)
        statuses=[]
        for step in range(4):
            lr=(step+1)*1e-5/50
            ref.param_groups[0]["lr"]=alt.param_groups[0]["lr"]=lr
            for micro in range(16):
                for p,q in zip(native,candidate):
                    g=torch.randn_like(p)*(micro+1)/136
                    p.backward(g)
                    q.backward(g)
            torch.cuda.synchronize()
            for p,q in zip(native,candidate):
                if q in alt.dirty:
                    assert torch.equal(p.grad.cpu().view(-1),alt.staged[q])
                else:
                    assert torch.equal(p.grad,q.grad)
            g1=torch.nn.utils.clip_grad_norm_(native,1.,foreach=False)
            g2=alt.clip_grad_norm_(candidate,1.,foreach=False)
            assert torch.equal(g1,g2),(g1,g2)
            ref.step();alt.step()
            for p,q in zip(native,candidate):
                assert torch.equal(p,q)
                for k in ("exp_avg","exp_avg_sq"):
                    assert torch.equal(ref.state[p][k].cpu().view(-1),alt.state[q][k])
                assert ref.state[p]["step"].item()==alt.state[q]["step"]
            ref.zero_grad(set_to_none=True);alt.zero_grad(set_to_none=True)
            statuses.append({"step":step+1,"microbatch_backward_calls":16,"lr":lr,"gradient_norm":float(g1),"bitwise_equal_gradients_norm_parameters_and_both_moments":True})
        result={"status":"pass","params":sum(p.numel() for p in native),"steps":statuses}
        (root/"gradient_adamw_parity.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)

if __name__=="__main__":check()

