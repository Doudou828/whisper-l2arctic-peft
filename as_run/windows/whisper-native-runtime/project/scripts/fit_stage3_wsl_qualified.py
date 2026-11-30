"""Run one exclusive WSL stage with a live three-update qualification, preserving the optimizer across approval."""
import datetime,hashlib,json,math,os,platform,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts import fit_sequential_sft_prompt as fit
from scripts.diagnose_final_stage_wsl import prep,guest,free,NATIVE
from scripts.sequential_validation_offload import offloaded_validation
from scripts.sequential_gradient_staging import StagedOffloadedAdamW
import torch
RUN=fit.OUT
D=RUN/"sft/stage3"
CONTROL=RUN/"wsl_stage3_exclusive"
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,d):fit.write_json(p,d)
def read(p):return json.loads(p.read_text())
def records(p):return [json.loads(l) for l in p.open(encoding="utf-8")]
def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def initialize():
    CONTROL.mkdir(exist_ok=True)
    assert not (D/"deployment.json").exists()
    pre=free()
    if pre<3000 or guest()<10240:
        print("Insufficient available memory before creating a WSL stage",pre,guest(),flush=True);raise SystemExit(75)
    torch.cuda.init()
    after=free()
    ordinary=pre>=7300 and after>=6300
    ceiling=min(3000,after-620,pre-840) if not ordinary else None
    print("WSL prospective allocator",pre,after,ceiling,"MiB before/after context/ceiling",flush=True)
    if not ordinary and ceiling<2040:
        print("Capacity changed; no new fit has started",flush=True);raise SystemExit(75)
    if ceiling:torch.cuda.set_per_process_memory_fraction(ceiling*2**20/torch.cuda.get_device_properties(0).total_memory)
    a=D/"attempts"
    a.mkdir(parents=True,exist_ok=True)
    i=max(2,max((int(k.name) for k in a.iterdir() if k.name.isdigit()),default=0))+1
    attempt=a/f"{i:03d}";attempt.mkdir()
    preflight,rows=prep()
    incoming=D.parent/"stage2/deployment.json"
    dep=read(incoming);weight=ROOT/dep["checkpoint"]/"model.safetensors"
    assert digest(weight)==preflight["incoming_weight_sha256"]
    reference=NATIVE/"runs/sequential_sft_prompt_18781/sft/stage3/attempts/002"
    original=records(reference/"training_log.jsonl")
    assert len(original)>=3
    ctx={"attempt":attempt.relative_to(ROOT).as_posix(),"platform":"WSL Ubuntu-Recovered","mode":"ordinary" if ordinary else "offload","incoming_sha256":preflight["incoming_weight_sha256"],"order_sha256":preflight["ordered_16_id_sha256"],"training_seed":18783,"initial_free_mib":pre,"post_init_free_mib":after,"allocator_cap_mib":ceiling,"updates":[],"started_utc":now()}
    write(attempt/"execution_protocol.json",{"platform":"WSL Ubuntu-Recovered","pytorch":torch.__version__,"transformers":fit.transformers.__version__,"entrypoint_sha256":digest(Path(__file__)),"native_trainer_sha256":digest(ROOT/"scripts/fit_sequential_sft_prompt.py"),"frozen_protocol_sha256":digest(RUN/"protocol.json"),"effective_batch":16,"training_microbatch":1,"validation_dtype":"float32","validation_batch":16,"max_new_tokens":424,"mode":ctx["mode"]})
    if not ordinary:
        proof=NATIVE.parent/"native_lowmem_sft_verified.json"
        write(attempt/"low_memory_protocol.json",{"code_sha256":{p.name:digest(p) for p in [Path(__file__),ROOT/"scripts/sequential_validation_offload.py",ROOT/"scripts/sequential_gradient_staging.py",ROOT/"scripts/sequential_offloaded_adamw.py"]},"verification_sha256":digest(proof),"effective_batch":16,"native_microbatch":1,"validation_dtype":"float32","validation_batch":16,"max_new_tokens":424})
    write(CONTROL/"started.json",ctx)
    return attempt,ordinary,ctx,reference,original

def main():
    attempt,ordinary,ctx,reference,original=initialize()
    allowed=CONTROL/"continue.json"
    if allowed.exists():raise RuntimeError("Stale qualification signal; new run must be isolated")
    before=fit.validation
    validations=[]
    def valid(model,processor,rows,dest,epoch):
        if ordinary:result=before(model,processor,rows,dest,epoch)
        else:
            ids={k:id(v) for k,v in model.named_parameters()}
            with offloaded_validation(model):result=before(model,processor,rows,dest,epoch)
            assert ids=={k:id(v) for k,v in model.named_parameters()}
            validations.append({"epoch":epoch,"seconds":result["validation_seconds"],"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"end_free_mib":free()})
            write(attempt/"low_memory_execution.json",{"allocator_cap_mib":ctx["allocator_cap_mib"],"validation":validations,"training_microbatch":1,"validation_batch":16})
            torch.cuda.empty_cache()
        if epoch==0:
            def byid(path):return {r["id"]:(r["reference"],r["hypothesis"],r["generation_limit_reached"]) for r in records(path)}
            a=byid(ROOT/result["predictions"]);b=byid(reference/"validation_epoch_0/l2_val_dual.predictions.jsonl")
            assert a.keys()==b.keys()
            ctx["incoming_validation"]={"recordings":len(a),"raw_hypothesis_or_limit_differences":[k for k in a if a[k]!=b[k]],"wsl_wer":result["wer_percent"],"windows_wer":read(reference/"validation_epoch_0/l2_val_dual.metrics.json")["wer_percent"],"seconds":result["validation_seconds"]}
        return result
    fit.validation=valid
    if not ordinary:
        def build(ps,**opts):
            obj=StagedOffloadedAdamW(ps,**opts);fit.torch.nn.utils.clip_grad_norm_=obj.clip_grad_norm_;return obj
        fit.torch.optim.AdamW=build
    original_sync=fit.synchronize
    start=[None]
    def sync(t,dev):
        out=original_sync(t,dev)
        if start[0] is None:start[0]=time.perf_counter()
        return out
    fit.synchronize=sync
    actual_ids=[]
    source_audio=fit.load_audio
    train=fit.load_manifest(fit.DATA/"stage3_train.jsonl")
    audio_to_id={str((ROOT/r["audio"]).resolve()):r["id"] for r in train}
    def capture(path):
        if len(actual_ids)<48:actual_ids.append(audio_to_id[str(path.resolve())])
        return source_audio(path)
    fit.load_audio=capture
    class Stream:
        def __init__(self,inner):self.inner=inner
        def __enter__(self):self.inner.__enter__();return self
        def __exit__(self,*a):return self.inner.__exit__(*a)
        def write(self,txt):
            ret=self.inner.write(txt)
            if len(ctx["updates"])>=3:return ret
            step=json.loads(txt);i=step["step"]
            torch.cuda.synchronize()
            end=time.perf_counter()
            wall=end-start[0];start[0]=end
            expected=original[i-1]
            ids=actual_ids[16*(i-1):16*i]
            stamp=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
            evidence={"step":i,"seconds":wall,"examples":step["examples"],"actual_16_id_sha256":stamp,"ids_match":stamp==ctx["order_sha256"][i-1],"loss":step["loss"],"windows_loss":expected["loss"],"loss_parity":abs(step["loss"]-expected["loss"])<=2e-5,"gradient_norm":step["gradient_norm"],"windows_gradient_norm":expected["gradient_norm"],"norm_parity":abs(step["gradient_norm"]-expected["gradient_norm"])<=1e-5+1e-4*abs(expected["gradient_norm"]),"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,"free_mib":free()}
            ctx["updates"].append(evidence)
            write(attempt/"first_three_updates.json",ctx)
            print("WSL calibration",evidence,flush=True)
            if i==3:
                ctx["qualification_utc"]=now()
                ctx["all_three_pass"]=all(x["ids_match"] and x["examples"]==16 and x["loss_parity"] and x["norm_parity"] for x in ctx["updates"])
                write(CONTROL/"qualification.json",ctx)
                while not allowed.exists():time.sleep(2)
                verdict=read(allowed)
                if not verdict.get("continue") or verdict.get("attempt")!=ctx["attempt"]:raise RuntimeError("WSL qualification not accepted")
            return ret
    class ObservedPath(type(Path())):
        def open(self,*a,**kw):
            result=super().open(*a,**kw)
            return Stream(result) if self.name=="training_log.jsonl" and a and a[0]=="x" else result
    native_write=fit.write_json
    def portable_result(p,item):
        if p.name in ("deployment.json","fit_summary.json"):
            item={**item,"execution_platform":"WSL Ubuntu-Recovered","selection_dtype_batch":"float32, 16"}
        return native_write(p,item)
    fit.write_json=portable_result
    fit.train_stage("sft",3,ObservedPath(attempt))
    print("Published WSL authoritative stage",attempt,flush=True)
if __name__=="__main__":main()

