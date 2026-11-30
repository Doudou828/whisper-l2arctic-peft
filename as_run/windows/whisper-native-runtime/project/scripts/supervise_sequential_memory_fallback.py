"""Prefer the frozen native GPU fit and allow verified capped fits while free memory is constrained."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_sequential_sft_prompt as original
from scripts.sequential_driver_guard import gpu_free,cuda_health,run_fit
OUT=original.OUT


def next_stage(method):
    for stage in (1,2,3):
        if not (OUT/method/f"stage{stage}"/"deployment.json").is_file():
            return stage


def run():
    with (OUT/".fit.lock").open("a") as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original.freeze()
        original.registry()
        bumps={}
        need_health=True
        while True:
            if gpu_free()==0 or (need_health and not cuda_health()):
                original.event("awaiting_healthy_wsl_cuda")
                time.sleep(45)
                continue
            need_health=False
            nexts={m:next_stage(m) for m in original.METHODS}
            if all(s is None for s in nexts.values()):
                original.registry()
                original.event("all_six_stage_fits_verified")
                return
            with original.LOCK.open("a") as gpu_lock:
                fcntl.flock(gpu_lock,fcntl.LOCK_EX)
                free=gpu_free()
                time.sleep(2)
                free=min(free,gpu_free())
                allowed=[]
                for m,s in nexts.items():
                    if s is None:continue
                    for mode,threshold in [("native",original.MIN_FREE_MIB[m]),("offload",2950 if m=="prompt" else 3100)]:
                        if mode=="offload" and m=="sft" and not (OUT/"lowmem_probe/sft_enable.json").exists():continue
                        if free>=threshold+bumps.get((m,s,mode),0):
                            allowed.append((0 if mode=="native" else 1,s,original.METHODS.index(m),m,mode))
                if allowed:
                    _,stage,_,method,mode=min(allowed)
                    parent=OUT/method/f"stage{stage}"/"attempts"
                    parent.mkdir(parents=True,exist_ok=True)
                    paths=[p for p in parent.iterdir() if p.name.isdigit()]
                    attempt=parent/f"{1+max((int(p.name) for p in paths),default=0):03d}"
                    attempt.mkdir()
                    script="fit_sequential_sft_prompt"+("_lowmem" if mode=="offload" else "")+".py"
                    used=[script,"fit_sequential_sft_prompt.py"]
                    if mode=="offload":
                        used.append("sequential_validation_offload.py")
                        if method=="sft":used.extend(["sequential_offloaded_adamw.py","sequential_gradient_staging.py"])
                    original.write(attempt/"execution_protocol.json",{"mode":mode,"initial_free_mib":free,"native_protocol":"runs/sequential_sft_prompt_18781/protocol.json","validation":"Greedy CUDA FP32 batch 16, max 424, incoming candidate plus each epoch, earliest ties","training":"Native frozen input order, microbatch, effective batch, optimizer, schedule and precision. Offload changes tensor residence between calls.","script_sha256":{n:original.sha(ROOT/"scripts"/n) for n in set(used)}})
                    original.event("stage_fit_started",method=method,stage=stage,mode=mode,free_mib=free,attempt=str(attempt.relative_to(ROOT)))
                    env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","OMP_NUM_THREADS":"4","TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1"}
                    code=run_fit([str(original.PY),"-u",str(ROOT/"scripts"/script),method,str(stage),str(attempt)],attempt,env)
                    if code==0 and (parent.parent/"deployment.json").exists():
                        dep=original.read(parent.parent/"deployment.json")
                        original.registry()
                        original.event("stage_deployed",method=method,stage=stage,best_epoch=dep["best_epoch"],kind=dep["kind"],val_wer=dep["best_val_wer"],mode=mode)
                    elif code==76:
                        need_health=True
                        original.event("cuda_driver_failure_retry_from_incoming",method=method,stage=stage,attempt=str(attempt.relative_to(ROOT)))
                    elif code==75:
                        key=method,stage,mode
                        bumps[key]=bumps.get(key,0)+256
                        original.event("retry_after_cuda_oom",method=method,stage=stage,mode=mode,increase_mib=bumps[key])
                    else:
                        raise RuntimeError(f"Fit failed with code {code}: {attempt/'run.log'}")
                else:
                    original.event("insufficient_free_vram",free_mib=free,next_stage=nexts)
            time.sleep(10 if allowed else 35)


if __name__=="__main__":run()

