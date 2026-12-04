"""Run one verified native GPU stage at a time with a shared Windows lock."""
from pathlib import Path
import hashlib,json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from filelock import FileLock
R=Path(__file__).resolve().parent; ROOT=R/"project"; OUT=ROOT/"runs/sequential_sft_prompt_18781"
def now():return datetime.now(timezone.utc).isoformat()
def event(name,**values):
 row={"utc":now(),"event":name,**values}
 with (R/"native_prompt_sft_events.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row)+"\n")
 print(row,flush=True)
def ready(s):
 docs=[ROOT/"data/followup_18781"/f"stage{s}_{k}.jsonl" for k in ("train","val")]
 try:
  paths=[ROOT/json.loads(l)["audio"] for p in docs for l in p.open(encoding="utf-8")]
  return all(p.is_file() and p.stat().st_size>44 for p in paths)
 except (FileNotFoundError,OSError):return False
def sha(p):
 with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check_receipt(m,s):
 p=OUT/m/f"stage{s}/deployment.json"
 t=json.loads(p.read_text())
 assert t["method"]==m and t["stage"]==s and t["steps"]==t["max_updates"] and len(t["validation"])==4
 assert t["best_epoch"]==min(range(4),key=lambda e:t["validation"][e]["wer_percent"])
 if t["checkpoint"]:
  name={"full":"model.safetensors","prompt":"soft_prompt.safetensors"}[t["kind"]]
  assert sha(ROOT/t["checkpoint"]/name)==t["deployed_weights_sha256"]
 return t
def main():
 with FileLock(str(R/"native_prompt_sft_controller.lock"),timeout=0):
  result=json.loads((R/"frozen-sequential-inputs-verification.json").read_text())
  assert result["status"]=="verified"
  base=ROOT/"models/whisper-small/model.safetensors"
  pinned=json.loads((OUT/"stage0.json").read_text())["deployed_weights_sha256"]
  while not base.exists() or base.stat().st_size!=966995080:
   event("waiting_for_base");time.sleep(15)
  assert sha(base)==pinned
  env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"4","PYTHONUNBUFFERED":"1","PYTHONUTF8":"1"}
  env.pop("PYTHONPATH",None)
  lock=FileLock(str(R/"gpu.lock"))
  for s in (1,2,3):
   for m in ("prompt","sft"):
    receipt=OUT/m/f"stage{s}/deployment.json"
    if receipt.exists():check_receipt(m,s);continue
    while not ready(s):
     event("waiting_for_audio",method=m,stage=s);time.sleep(15)
    job=0
    while not receipt.exists():
     while shutil.disk_usage(R).free<((16 if m=="sft" else 13)*2**30):
      event("waiting_for_disk_headroom",method=m,stage=s,free_GiB=shutil.disk_usage(R).free/2**30);time.sleep(45)
     event("waiting_for_gpu",method=m,stage=s)
     with lock:
      raw=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=10)
      free=int(raw.splitlines()[0].strip())
      proof=R/f"native_lowmem_{m}_verified.json"
      native=free>=(7300 if m=="sft" else 5400)
      mode="ordinary" if native else "offload"
      permit=proof.is_file() and json.loads(proof.read_text())["status"]=="pass"
      if not native and not (permit and free>=(3100 if m=="sft" else 2850)):
       event("waiting_for_vram",method=m,stage=s,free_mib=free)
      else:
       job+=1
       log=R/f"native-{m}-stage{s}-{time.time_ns()}.log"
       event("native_fit_started",method=m,stage=s,mode=mode,free_mib=free,log=str(log))
       with log.open("w",encoding="utf-8") as f:
        proc=subprocess.run([sys.executable,"-u",str(R/("fit_native_frozen_stage.py" if native else "fit_native_lowmem_stage.py")),m,str(s)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
       if proc.returncode or not receipt.exists():
        txt=log.read_text(errors="replace")[-6500:]
        event("native_fit_failed",method=m,stage=s,code=proc.returncode,log=str(log))
        if job>=3 or not any(x in txt for x in ("CUDA error","out of memory","device is busy","paging file")):raise RuntimeError(f"Stage failed: {log}")
       else:
        t=check_receipt(m,s)
        event("native_deployment_ready",method=m,stage=s,best_epoch=t["best_epoch"],wer=t["best_val_wer"],receipt=receipt.relative_to(ROOT).as_posix())
     time.sleep(12)
  p=ROOT/"scripts/verify_sequential_sft_prompt.py"
  with (R/"native-fit-verification.log").open("w",encoding="utf-8") as f:
   subprocess.run([sys.executable,str(p)],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
  event("six_native_stage_fits_verified")
if __name__=="__main__":main()
