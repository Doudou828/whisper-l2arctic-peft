"""Run the frozen sequential trainer under an allocator cap, with validation-only lossless device transfers."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_sequential_sft_prompt as fit
from scripts.sequential_validation_offload import offloaded_validation


def free():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])


def main():
    args=argparse.ArgumentParser()
    args.add_argument("method",choices=["sft","prompt"])
    args.add_argument("stage",type=int)
    args.add_argument("attempt",type=Path)
    opt=args.parse_args()
    start_free=free()
    torch.cuda.init()
    cap=min(3000,start_free-1150,free()-768)
    if cap<(1800 if opt.method=="prompt" else 1940):
        print(f"Insufficient allocator headroom: cap {cap} MiB",flush=True)
        return 75
    torch.cuda.set_per_process_memory_fraction((cap*1024**2)/torch.cuda.get_device_properties(0).total_memory)
    native=fit.validation
    log={"method":opt.method,"stage":opt.stage,"initial_free_mib":start_free,"allocator_cap_mib":cap,"device":"cuda","dtype":"float32","validation_batch":16,"validation":[]}
    fast=None
    approved=fit.OUT/"lowmem_probe/batch4_enable.json"
    if approved.exists() and fit.read(approved)["exact"]:
        from scripts.sequential_fast_validation import FastValidation
        fast=FastValidation(opt.method,opt.stage,opt.attempt.resolve(),native)
        fit.write_json=fast.intercept
        log["validation_batch"]=4
        log["fast_validation_code_sha256"]=fit.sha256(ROOT/"scripts/sequential_fast_validation.py")
    cache=None
    cache_approved=opt.method=="prompt" and (fit.OUT/"lowmem_probe/prompt_cache_enable.json").exists()
    def validation(model,processor,rows,dest,epoch):
        nonlocal cache
        before={n:id(p) for n,p in model.named_parameters()}
        if fast:
            score=fast.limited(model,processor,rows,dest,epoch)
        else:
            with offloaded_validation(model):
                score=native(model,processor,rows,dest,epoch)
        if {n:id(p) for n,p in model.named_parameters()}!=before:
            raise ValueError("Validation changed parameter identities")
        if cache_approved and epoch==0:
            from scripts.sequential_prompt_encoder_cache import PromptEncoderCache
            train=fit.load_manifest(fit.DATA/f"stage{opt.stage}_train.jsonl")
            cache=PromptEncoderCache(model,train,opt.attempt/"encoder_cache",fit.load_audio)
            cache.processor=processor
            fit.load_audio=cache.load_audio
            log["cache_code_sha256"]=fit.sha256(ROOT/"scripts/sequential_prompt_encoder_cache.py")
        log["validation"].append({"epoch":epoch,"recordings":len(rows),"seconds":score["validation_seconds"],"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"free_after_mib":free()})
        fit.write_json(opt.attempt/"low_memory_execution.json",log)
        torch.cuda.empty_cache()
        return score
    fit.validation=validation
    if opt.method=="sft":
        from scripts.sequential_gradient_staging import StagedOffloadedAdamW
        def build(params,**kwargs):
            optimizer=StagedOffloadedAdamW(params,**kwargs)
            fit.torch.nn.utils.clip_grad_norm_=optimizer.clip_grad_norm_
            return optimizer
        fit.torch.optim.AdamW=build
    try:
        fit.train_stage(opt.method,opt.stage,opt.attempt.resolve())
        if cache is not None:
            cache.close()
            fit.load_audio=cache.audio
            cache=None
        if fast:fast.confirm()
        return 0
    except torch.OutOfMemoryError as exc:
        print(f"Stopped at allocator cap {cap} MiB: {exc}",flush=True)
        return 75


if __name__=="__main__":
    raise SystemExit(main())

