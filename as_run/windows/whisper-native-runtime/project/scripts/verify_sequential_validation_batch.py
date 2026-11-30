"""Verify native reduced-batch FP32 selection on the full stage-one incoming and trained-prompt candidate."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import fit_sequential_sft_prompt as fit
from scripts.fit_sequential_sft_prompt_lowmem import free
import torch
from transformers import WhisperForConditionalGeneration,WhisperProcessor
from scripts.soft_prompt import load_soft_prompt

def reduced_validation(model,processor,rows,dest,epoch,batch_size=4):
    saved=fit.evaluate_dataset
    def evaluate(name,rows,out,model,processor,normalizer,torch,args,dtype):
        args.batch_size=batch_size
        return saved(name,rows,out,model,processor,normalizer,torch,args,dtype)
    fit.evaluate_dataset=evaluate
    try:return fit.validation(model,processor,rows,dest,epoch)
    finally:fit.evaluate_dataset=saved


def main():
    p=fit.OUT/"prompt/stage1/deployment.json"
    while not p.exists():time.sleep(3)
    out=fit.OUT/"lowmem_probe/batch4_parity"
    out.mkdir(exist_ok=True)
    with Path("/tmp/whisper_18781_gpu.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        start=free()
        if start<2780:
            print(f"Insufficient headroom {start}",flush=True)
            return 75
        torch.cuda.init()
        cap=min(2200,start-1150,free()-768)
        torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
        torch.set_num_threads(3)
        deployment=fit.read(p)
        raw=fit.load_manifest(fit.DATA/"stage1_val.jsonl")
        processor=WhisperProcessor.from_pretrained(fit.BASE,local_files_only=True)
        processor.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
        cases=[(0,None),(deployment["best_epoch"],deployment["checkpoint"])]
        assert deployment["kind"]=="prompt" and cases[1][0]>0,"A trained selected prompt is required"
        checks=[]
        for epoch,ckpt in cases:
            model=WhisperForConditionalGeneration.from_pretrained(fit.BASE,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
            model.generation_config.forced_decoder_ids=None
            model.config.forced_decoder_ids=None
            if ckpt:model=load_soft_prompt(model,ROOT/ckpt)
            dest=out/f"epoch_{epoch}_{time.time_ns()}"
            fit_record=reduced_validation(model.to("cuda"),processor,raw,dest,epoch,4)
            def records(path):
                return {r["id"]:(r["hypothesis"],r["generation_limit_reached"]) for l in path.open() if (r:=json.loads(l))}
            large=records(ROOT/deployment["validation"][epoch]["predictions"])
            small=records(ROOT/fit_record["predictions"])
            diffs=[k for k in large if small[k]!=large[k]]
            if small.keys()!=large.keys():raise ValueError("ID mismatch")
            checks.append({"epoch":epoch,"recordings":len(small),"raw_transcript_or_cap_differences":diffs,"batch16_wer":deployment["validation"][epoch]["wer_percent"],"batch4_wer":fit_record["wer_percent"],"batch4_seconds":fit_record["validation_seconds"],"batch4_predictions":fit_record["predictions"],"batch16_predictions":deployment["validation"][epoch]["predictions"]})
            print(checks[-1],flush=True)
            del model
            torch.cuda.empty_cache()
        exact=all(not case["raw_transcript_or_cap_differences"] and case["batch16_wer"]==case["batch4_wer"] for case in checks)
        result={"exact":exact,"batch_size":4,"reference_batch_size":16,"dtype":"float32","method":"prompt","stage":1,"cases":checks,"allocator_cap_mib":cap}
        fit.write_json(out/"comparison.json",result)
        if exact:fit.write_json(fit.OUT/"lowmem_probe/batch4_enable.json",result)
        return 0

if __name__=="__main__":raise SystemExit(main())

