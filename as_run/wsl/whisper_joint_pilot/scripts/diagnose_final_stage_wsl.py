"""Bounded read-only preflight, or predeclared 3-step isolated WSL replay on verified native stage-2 weights."""
from datetime import datetime,timezone
import argparse,fcntl,hashlib,importlib.metadata,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
OUT=ROOT/"runs/sequential_sft_prompt_18781"
NATIVE=Path("/mnt/c/Users/Dongfeng Li/Documents/ChatGPT/18781/whisper-native-runtime/project")
PROBE=OUT/"wsl_stage3_probe"
PROBE.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(b):return hashlib.sha256(b).hexdigest()
def rows(p):return [json.loads(l) for l in p.open(encoding="utf-8")]
def write(n,data):
    p=PROBE/n;t=p.with_suffix(".new");t.write_text(json.dumps(data,indent=2)+"\n");t.replace(p)
def prep():
    d=read(OUT/"sft/stage2/deployment.json"); mirror=read(OUT/"native_mirror/sft-stage2.json")
    p=Path(d["checkpoint"])/"model.safetensors"
    assert d["deployed_weights_sha256"]==mirror["file_sha256"][p.as_posix()]
    assert (ROOT/p).stat().st_size==966995080
    t=ROOT/"data/followup_18781/stage3_train.jsonl"
    assert sha(t.read_bytes())==read(OUT/"protocol.json")["manifests_sha256"][t.name]
    order=read(OUT/"stage3_order_indices.json")[0];train=rows(t)
    batch=[train[i] for i in order[:48]]
    info=[]
    for row in batch:
        raw=(ROOT/row["audio"]).read_bytes();assert raw[:4]==b"RIFF"
        info.append({"id":row["id"],"audio_bytes":len(raw),"audio_sha256":sha(raw)})
    blocks=[sha(("\n".join(r["id"] for r in batch[i:i+16])+"\n").encode()) for i in (0,16,32)]
    result={"previous_checkpoint":d["checkpoint"],"incoming_weight_sha256":d["deployed_weights_sha256"],"training_seed":18783,"ordered_16_id_sha256":blocks,"target_row_audio":info,"versions":{k:importlib.metadata.version(k) for k in ("torch","transformers")},"guest_available_mib":guest()}
    write("cpu_preflight.json",result)
    return result,batch
def guest():
    return round(next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))/1024)
def free():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=6).splitlines()[0])
def benchmark():
    with (PROBE/"exclusive-diagnostic.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (PROBE/"gpu_result.json").exists(),"The single benchmark was already consumed"
        initial,batch=prep()
        import torch
        from transformers import WhisperForConditionalGeneration,WhisperProcessor
        from scripts import fit_sequential_sft_prompt as fit
        from scripts.sequential_validation_offload import offloaded_validation
        from scripts.sequential_gradient_staging import StagedOffloadedAdamW
        pre=free()
        if pre<4608 or guest()<10240:raise SystemExit("Capacity changed before torch initialization")
        t0=time.monotonic();torch.cuda.init();after=free()
        if after<3400:raise SystemExit("Capacity changed during CUDA startup")
        cap=min(2240,2560-max(256,pre-after))
        if cap<2010:raise SystemExit("Insufficient margin for bounded 2.5-GiB total diagnostic")
        torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
        result={"initial_free_mib":pre,"free_after_driver_context_init_mib":after,"allocator_cap_mib":cap,"estimated_context_mib":max(0,pre-after),"incoming_sha256":initial["incoming_weight_sha256"],"ordered_16_id_sha256":initial["ordered_16_id_sha256"],"updates":[],"status":"started","requested_update_count":3}
        write("gpu_result.json",result)
        torch.manual_seed(18783);torch.set_num_threads(4)
        model=WhisperForConditionalGeneration.from_pretrained(ROOT/initial["previous_checkpoint"],local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
        proc=WhisperProcessor.from_pretrained(fit.BASE,local_files_only=True)
        proc.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
        model.config.forced_decoder_ids=None;model.generation_config.forced_decoder_ids=None
        model.to("cuda").eval()
        val=fit.load_manifest(fit.DATA/"stage3_val.jsonl")[:16]
        with offloaded_validation(model):
            score=fit.validation(model,proc,val,PROBE/"validation_first_native_batch",0)
        ref=NATIVE/"runs/sequential_sft_prompt_18781/sft/stage3/attempts/002/validation_epoch_0/l2_val_dual.predictions.jsonl"
        hyp=lambda q:{r["id"]:(r["hypothesis"],r["generation_limit_reached"]) for r in rows(q)}
        reference=hyp(ref);actual=hyp(ROOT/score["predictions"])
        result["native_validation"]={"utterances":16,"raw_transcript_and_cap_flag_mismatches":[k for k,v in actual.items() if v!=reference[k]],"wall_seconds":score["validation_seconds"]}
        write("gpu_result.json",result)
        torch.cuda.empty_cache()
        model.requires_grad_(True);model.config.apply_spec_augment=False;model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False});model.train()
        ps=[p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for p in ps)==241734912
        opt=StagedOffloadedAdamW(ps,lr=1e-5/50,foreach=False,weight_decay=0)
        native=rows(NATIVE/"runs/sequential_sft_prompt_18781/sft/stage3/attempts/002/training_log.jsonl")
        for i in range(3):
            if time.monotonic()-t0>260:break
            b=batch[16*i:16*(i+1)];target=fit.full_teacher(model,proc.tokenizer,[r["text"] for r in b],"cuda")
            total=int((target["labels"]!=-100).sum());lsum=0.
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();st=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            for j,r in enumerate(b):
                audio=fit.load_audio(ROOT/r["audio"])[0]
                features=proc.feature_extractor([audio],sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
                labels={k:v[j:j+1] for k,v in target.items()}
                n=int((labels["labels"]!=-100).sum())
                loss=model(input_features=features,**labels,use_cache=False).loss
                assert torch.isfinite(loss)
                (loss*(n/total)).backward()
                lsum+=float(loss.detach())*n
                del loss,features,labels
            norm=float(opt.clip_grad_norm_(ps,1.,foreach=False));assert math.isfinite(norm)
            opt.step();opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=(i+2)*1e-5/50
            torch.cuda.synchronize()
            compare=native[i]
            row={"step":i+1,"seconds":time.perf_counter()-st,"gpu_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"gpu_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"end_free_mib":free(),"loss":lsum/total,"native_loss":compare["loss"],"norm":norm,"native_norm":compare["gradient_norm"],"examples":len(b)}
            row["loss_parity"]=abs(row["loss"]-row["native_loss"])<=2e-5
            row["norm_parity"]=abs(norm-compare["gradient_norm"])<=1e-5+1e-4*abs(compare["gradient_norm"])
            result["updates"].append(row);write("gpu_result.json",result);print(row,flush=True)
            if row["end_free_mib"]<780:break
        result["status"]="complete" if len(result["updates"])==3 else "bounded_partial"
        write("gpu_result.json",result)
if __name__=="__main__":
    import math
    if "--gpu" in sys.argv:benchmark()
    else:print(json.dumps(prep()[0] | {"target_row_audio":"48 waveforms verified"},indent=2))

