"""Select a runnable stage from either independent continuation, preferring ordinary native CUDA fits."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from filelock import FileLock
from supervise_native_prompt_sft import R,ROOT,OUT,ready,check_receipt,sha,event
def required(m):return 7300 if m=="sft" else 5400
def main():
 with FileLock(str(R/"native_prompt_sft_controller.lock"),timeout=10):
    verified=json.loads((R/"frozen-sequential-inputs-verification.json").read_text())
    assert verified["status"]=="verified"
    assert sha(ROOT/"models/whisper-small/model.safetensors")==json.loads((OUT/"stage0.json").read_text())["deployed_weights_sha256"]
    root_env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"4","PYTHONUNBUFFERED":"1","PYTHONUTF8":"1"}
    root_env.pop("PYTHONPATH",None)
    lock=FileLock(str(R/"gpu.lock"))
    bumps={}
    while True:
        pending={}
        for m in ("prompt","sft"):
            s=next((i for i in (1,2,3) if not (OUT/m/f"stage{i}/deployment.json").exists()),None)
            if s is not None and ready(s):pending[m]=s
        if not pending:
            if all((OUT/m/"stage3/deployment.json").exists() for m in ("prompt","sft")):break
            time.sleep(20);continue
        event("waiting_for_gpu",pending=pending)
        launched=False
        with lock:
            free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()[0])
            candidates=[]
            for m,s in pending.items():
                if (OUT/m/f"stage{s}/deployment.json").exists():continue
                if s>1 and not (OUT/m/f"stage{s-1}/deployment.json").exists():continue
                if shutil.disk_usage(R).free<((16 if m=="sft" else 13)*2**30):continue
                route=R/"sft_stage3_execution_route.json"
                forced=(m,s)==("sft",3) and route.is_file() and json.loads(route.read_text())["decision"]=="switch_to_verified_offload"
                if not forced and free>=required(m)+bumps.get((m,s,"ordinary"),0):candidates.append((0,s,m,"ordinary"))
                proof=R/f"native_lowmem_{m}_verified.json"
                if proof.is_file() and json.loads(proof.read_text())["status"]=="pass" and free>=(3400 if m=="sft" else 2950)+bumps.get((m,s,"offload"),0):candidates.append((1,s,m,"offload"))
            if candidates:
                _,s,m,mode=min(candidates)
                receipt=OUT/m/f"stage{s}/deployment.json"
                script="fit_native_frozen_stage.py" if mode=="ordinary" else "fit_native_lowmem_stage.py"
                log=R/f"native-{m}-stage{s}-{time.time_ns()}.log"
                event("native_fit_started",method=m,stage=s,mode=mode,free_mib=free,log=str(log))
                launched=True
                with log.open("w",encoding="utf-8") as f:
                    proc=subprocess.run([sys.executable,"-u",str(R/script),m,str(s)],cwd=ROOT,env=root_env,stdout=f,stderr=subprocess.STDOUT)
                if proc.returncode or not receipt.exists():
                    tail=log.read_text(errors="replace")[-6500:]
                    event("native_fit_failed",method=m,stage=s,mode=mode,code=proc.returncode,log=str(log))
                    if not any(x in tail for x in ("CUDA error","out of memory","device is busy","paging file","Insufficient allocator ceiling")):raise RuntimeError(f"Stage failed: {log}")
                    bumps[m,s,mode]=bumps.get((m,s,mode),0)+384
                else:
                    data=check_receipt(m,s)
                    event("native_deployment_ready",method=m,stage=s,mode=mode,best_epoch=data["best_epoch"],wer=data["best_val_wer"],receipt=receipt.relative_to(ROOT).as_posix())
            else:event("waiting_for_vram",pending=pending,free_mib=free)
        time.sleep(12 if launched else 15)
    with (R/"native-fit-verification.log").open("w",encoding="utf-8") as f:
        subprocess.run([sys.executable,str(ROOT/"scripts/verify_sequential_sft_prompt.py")],cwd=ROOT,env=root_env,stdout=f,stderr=subprocess.STDOUT,check=True)
    event("six_native_stage_fits_verified")
if __name__=="__main__":main()

