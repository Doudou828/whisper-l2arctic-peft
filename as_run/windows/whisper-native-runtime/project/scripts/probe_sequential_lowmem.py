"""Isolated memory/throughput measurements using native sequential optimizer inputs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"runs/sequential_sft_prompt_18781/lowmem_probe"


def free():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])


def main():
    import torch
    from transformers import WhisperForConditionalGeneration,WhisperProcessor
    from scripts.fit_sequential_sft_prompt import BASE,DATA,load_manifest,load_audio,validation,prompt_teacher,full_teacher,attach_soft_prompt
    from scripts.fit_sequential_sft_prompt import OUT as FIT_OUT
    args=argparse.ArgumentParser()
    args.add_argument("method",choices=["prompt","sft"])
    args.add_argument("--updates",type=int,default=2)
    args.add_argument("--subset",type=int,default=16)
    args.add_argument("--offload",action="store_true")
    args.add_argument("--grad-stage",action="store_true")
    args=args.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(18781)
    OUT.mkdir(exist_ok=True)
    attempt=OUT/(args.method+"_"+str(time.time_ns()))
    attempt.mkdir()
    log={"method":args.method,"trial":str(attempt.relative_to(ROOT))}
    with Path("/tmp/whisper_18781_gpu.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        initial=free()
        if initial>=(5400 if args.method=="prompt" else 7300):
            print("Normal fit has priority, skipping low-memory probe",flush=True)
            return
        if initial<2650:
            print("Insufficient headroom for probe",initial,flush=True)
            return
        try:
            torch.cuda.init()
            # Include cuBLAS/SDPA module loading and driver fluctuations within the 768 MiB reserve.
            cap=min(2580,initial-1150,free()-768)
            torch.cuda.set_per_process_memory_fraction((cap*1024**2)/torch.cuda.get_device_properties(0).total_memory)
            log.update(free_before_mib=initial,free_after_init_mib=free(),allocator_ceiling_mib=cap)
            print(log,flush=True)
            processor=WhisperProcessor.from_pretrained(BASE,local_files_only=True)
            processor.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
            model=WhisperForConditionalGeneration.from_pretrained(BASE,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa").to('cuda')
            model.generation_config.forced_decoder_ids=None
            model.config.forced_decoder_ids=None
            val=load_manifest(DATA/"stage1_val.jsonl")[:args.subset]
            t=time.perf_counter()
            from scripts.sequential_validation_offload import offloaded_validation
            from contextlib import nullcontext
            def validate(out,epoch,rows):
                with offloaded_validation(model) if args.offload else nullcontext():
                    return validation(model,processor,rows,attempt/out,epoch)
            if args.offload:
                small=val[:4]
                actual=validation(model,processor,small,attempt/"parity_native4",0)
                candidate=validate("parity_offload4",0,small)
                def read_hyp(x):
                    return [json.loads(l)["hypothesis"] for l in (ROOT/x["predictions"]).read_text().splitlines()]
                assert read_hyp(actual)==read_hyp(candidate)
                log["small_native_parity"]=True
                torch.cuda.empty_cache()
            score=validate("validation16",0,val)
            log.update(validation_seconds=time.perf_counter()-t,validation_peak_mib=torch.cuda.max_memory_reserved()/2**20,validation_wer=score["wer_percent"])
            print("validation",log,flush=True)
            torch.cuda.empty_cache()
            if args.method=="prompt":
                attach_soft_prompt(model,20,18781)
                model.to("cuda").eval()
                teacher=prompt_teacher
                micro=4
            else:
                from scripts.sequential_offloaded_adamw import ChunkedOffloadedAdamW
                model.requires_grad_(True)
                model.config.apply_spec_augment=False
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
                model.train()
                teacher=full_teacher
                micro=1
            ps=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(ps,lr=1e-3/50,weight_decay=0) if args.method=="prompt" else ChunkedOffloadedAdamW(ps,lr=1e-5/50,weight_decay=0)
            clip=torch.nn.utils.clip_grad_norm_
            if args.grad_stage:
                from scripts.sequential_gradient_staging import StagedOffloadedAdamW
                opt=StagedOffloadedAdamW(ps,lr=1e-5/50,weight_decay=0,foreach=False)
                clip=opt.clip_grad_norm_
            train=load_manifest(DATA/"stage1_train.jsonl")
            order=json.loads((FIT_OUT/"stage1_order_indices.json").read_text())[0]
            torch.cuda.reset_peak_memory_stats()
            timings=[]
            for update in range(args.updates):
                batch=[train[i] for i in order[16*update:16*(update+1)]]
                target=teacher(model,processor.tokenizer,[r["text"] for r in batch],"cuda")
                tokens=int((target["labels"]!=-100).sum().item())
                torch.cuda.synchronize()
                start=time.perf_counter()
                for k in range(0,len(batch),micro):
                    part=batch[k:k+micro]
                    audio=[load_audio(ROOT/r["audio"])[0] for r in part]
                    feats=processor.feature_extractor(audio,sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
                    tt={n:t[k:k+len(part)] for n,t in target.items()}
                    nt=int((tt["labels"]!=-100).sum().item())
                    if args.method=="prompt":
                        with torch.no_grad():
                            enc=model.model.encoder(feats,return_dict=True)
                        loss=model(encoder_outputs=enc,**tt,use_cache=False).loss
                    else:
                        loss=model(input_features=feats,**tt,use_cache=False).loss
                    (loss*(nt/tokens)).backward()
                    del loss,feats,tt
                norm=clip(ps,1.,**({"foreach":False} if args.method=="sft" else {}))
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                timings.append(time.perf_counter()-start)
                print("step",update+1,"s",timings[-1],"free MiB",free(),flush=True)
            log.update(update_seconds=timings,peak_train_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_train_reserved_mib=torch.cuda.max_memory_reserved()/2**20,free_after_training_mib=free())
            torch.cuda.empty_cache()
            score=validate("validation16_afterfit",1,val)
            log.update(postfit_validation_reserved_mib=torch.cuda.max_memory_reserved()/2**20,postfit_wer=score["wer_percent"],status="pass")
        except torch.OutOfMemoryError as e:
            import traceback
            log.update(status="stopped_at_memory_cap",trace=traceback.format_exc()[-2500:],message=str(e),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        finally:
            print(log,flush=True)
            (attempt/"probe.json").write_text(json.dumps(log,indent=2)+"\n")


if __name__=="__main__":
    main()

