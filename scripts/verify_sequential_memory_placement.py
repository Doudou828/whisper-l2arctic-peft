"""Validate low-memory GPU execution against the original native FP32 outputs and optimizer."""
from pathlib import Path
import argparse
import gc,json,math,sys,os,time
from filelock import FileLock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from scripts import fit_sequential_sft_prompt as fit
from scripts.sequential_validation_offload import offloaded_validation
from scripts.sequential_gradient_staging import StagedOffloadedAdamW
from scripts.sequential_memory_placement import cap_gpu,free,module_sha256
from transformers import WhisperForConditionalGeneration,WhisperProcessor

def optimizer_parity():
    torch.manual_seed(18781)
    a=[torch.nn.Parameter(torch.randn(s,device="cuda")) for s in [(768,768),(8,768),(1541,923),(5,),()]]
    b=[torch.nn.Parameter(p.detach().clone()) for p in a]
    old=torch.optim.AdamW(a,lr=1e-5,foreach=False,weight_decay=0)
    new=StagedOffloadedAdamW(b,lr=1e-5,stage_ratio=.6,chunk_elements=65536)
    for step in range(4):
        old.param_groups[0]["lr"]=new.param_groups[0]["lr"]=(step+1)*1e-5/50
        for micro in range(16):
            for p,q in zip(a,b):
                g=torch.randn_like(p)*(micro+1)/136
                p.backward(g);q.backward(g)
        torch.cuda.synchronize()
        for p,q in zip(a,b):
            assert torch.equal(p.grad.cpu().view(-1),new.staged[q]) if q in new.dirty else torch.equal(p.grad,q.grad)
        assert torch.equal(torch.nn.utils.clip_grad_norm_(a,1.,foreach=False),new.clip_grad_norm_(b,1.,foreach=False))
        old.step();new.step()
        for p,q in zip(a,b):
            assert torch.equal(p,q)
            assert all(torch.equal(old.state[p][k].cpu().view(-1),new.state[q][k]) for k in ("exp_avg","exp_avg_sq"))
        old.zero_grad(set_to_none=True);new.zero_grad(set_to_none=True)
    for h in new.hooks:h.remove()
    return {"trainable_values":sum(p.numel() for p in a),"updates":4,"microbatch_backward_per_update":16,"bitwise_equal":["all accumulated gradients","global clipped norm","parameters","first moment","second moment"]}

def model_for(kind,ckpt):
    model=WhisperForConditionalGeneration.from_pretrained(ROOT/ckpt if kind=="full" else fit.BASE,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
    model.config.forced_decoder_ids=None;model.generation_config.forced_decoder_ids=None
    if kind=="prompt":model=fit.load_soft_prompt(model,ROOT/ckpt)
    return model.to("cuda").eval()

def work(method):
    initial,cap=cap_gpu(1780 if method=="prompt" else 1930)
    torch.manual_seed(18781)
    torch.set_num_threads(4)
    dep=fit.read(fit.OUT/method/"stage1/deployment.json")
    stageval=fit.load_manifest(fit.DATA/"stage1_val.jsonl")
    selected=dep["best_epoch"]
    testrows=stageval[:16]+stageval[160:176]
    p=WhisperProcessor.from_pretrained(fit.BASE,local_files_only=True)
    p.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
    output=fit.OUT/"lowmem_native_probe"/f"{method}_{time.time_ns()}"
    output.mkdir(parents=True)
    result={"method":method,"free_at_start_mib":initial,"cap_mib":cap,"validations":[],"status":"incomplete"}
    if method=="sft":
        result["exact_optimizer_check"]=optimizer_parity();gc.collect();torch.cuda.empty_cache()
    for label,epoch,kind,ckpt in [("incoming",0,"base",None),("selected",selected,dep["kind"],dep["checkpoint"])]:
        model=model_for(kind,ckpt)
        before={k:id(v) for k,v in model.named_parameters()}
        with offloaded_validation(model):
            score=fit.validation(model,p,testrows,output/f"{label}_epoch_{epoch}",epoch)
        assert before=={k:id(v) for k,v in model.named_parameters()}
        def records(path):return {x["id"]:(x["hypothesis"],x["generation_limit_reached"]) for l in path.open(encoding="utf-8") if (x:=json.loads(l))}
        reference=records(ROOT/dep["validation"][epoch]["predictions"])
        new=records(ROOT/score["predictions"])
        assert len(new)==32
        differences=[k for k,v in new.items() if reference[k]!=v]
        result["validations"].append({"epoch":epoch,"rows":len(new),"raw_transcript_or_limit_flag_differences":differences,"seconds":score["validation_seconds"],"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20})
        print(result["validations"][-1],flush=True)
        assert not differences
        if label=="incoming":del model;gc.collect();torch.cuda.empty_cache()
    full=method=="sft"
    if full:
        model.requires_grad_(True);model.config.apply_spec_augment=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    elif dep["kind"]=="base":
        fit.attach_soft_prompt(model,20,fit.SEED)
        model.to("cuda")
    model.train(full)
    params=[v for v in model.parameters() if v.requires_grad]
    opt=StagedOffloadedAdamW(params,lr=1e-5/50,foreach=False,weight_decay=0) if full else torch.optim.AdamW(params,lr=1e-3/50,weight_decay=0)
    clip=opt.clip_grad_norm_ if full else torch.nn.utils.clip_grad_norm_
    teacher=fit.full_teacher if full else fit.prompt_teacher
    micro=1 if full else 4
    rows=fit.load_manifest(fit.DATA/"stage2_train.jsonl")
    order=fit.read(fit.OUT/"stage2_order_indices.json")[0]
    result["updates"]=[]
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        start=time.perf_counter()
        batch=[rows[j] for j in order[16*step:16*(step+1)]]
        target=teacher(model,p.tokenizer,[r["text"] for r in batch],"cuda")
        total=int((target["labels"]!=-100).sum())
        opt.zero_grad(set_to_none=True)
        for k in range(0,16,micro):
            part=batch[k:k+micro]
            aud=[fit.load_audio(ROOT/r["audio"])[0] for r in part]
            feat=p.feature_extractor(aud,sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
            inputs={name:t[k:k+micro] for name,t in target.items()}
            n=int((inputs["labels"]!=-100).sum())
            if full:loss=model(input_features=feat,**inputs,use_cache=False).loss
            else:
                with torch.no_grad():enc=model.model.encoder(feat,return_dict=True)
                loss=model(encoder_outputs=enc,**inputs,use_cache=False).loss
            assert torch.isfinite(loss)
            (loss*(n/total)).backward()
            del loss,feat,inputs
        g=clip(params,1.,**({"foreach":False} if full else {}));assert torch.isfinite(g)
        opt.step();opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=(step+2)*(1e-5 if full else 1e-3)/50
        torch.cuda.synchronize()
        result["updates"].append({"effective_batch":16,"microbatch":micro,"seconds":time.perf_counter()-start,"gradient_norm":float(g),"free_mib":free(),"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20})
        print(result["updates"][-1],flush=True)
    result["status"]="pass"
    (output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    result["module_sha256"] = module_sha256(method)
    fit.write_json(fit.OUT/f"memory_placement_{method}_verified.json", result)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("prompt","sft"))
    parser.add_argument("--gpu-lock",type=Path,default=ROOT/"runs/sequential-method-ranking-18781/.gpu.lock")
    args=parser.parse_args()
    os.chdir(ROOT)
    args.gpu_lock.parent.mkdir(exist_ok=True,parents=True)
    with FileLock(str(args.gpu_lock)):
        work(args.method)

