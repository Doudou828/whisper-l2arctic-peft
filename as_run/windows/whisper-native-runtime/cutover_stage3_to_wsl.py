"""Perform the explicit, exclusive WSL handoff while retaining the non-deployed native attempts."""
import json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from filelock import FileLock
import psutil
R=Path(__file__).resolve().parent
ROOT="/home/dfli/18781/whisper_joint_pilot"
D=R/"project/runs/sequential_sft_prompt_18781/sft/stage3"
def process_matches(script,tail=None):
 out=[]
 for p in psutil.process_iter(["name","cmdline"]):
  try:
   a=p.info["cmdline"] or []
   if p.info["name"].lower()!="python.exe" or not any(Path(x).name==script for x in a[1:]):continue
   if tail is not None and a[-len(tail):]!=tail:continue
   if Path(p.cwd()).resolve() not in [R.resolve(),(R/"project").resolve()]:continue
   out.append(p)
  except psutil.Error:pass
 return out
def kill_own(procs):
 for p in sorted(procs,key=lambda p:len(p.parents()),reverse=True):
  try:p.terminate()
  except psutil.NoSuchProcess:pass
 _,surv=psutil.wait_procs(procs,timeout=20)
 if surv:raise RuntimeError(f"Targeted process remained: {[p.pid for p in surv]}")
def main():
 permit=R/"authorize_stage3_wsl_handoff.json"
 assert permit.is_file() and json.loads(permit.read_text())["authorized"] is True,"Explicit handoff required"
 assert not (D/"deployment.json").exists()
 watchers=process_matches("queue_single_wsl_probe.py")
 for p in watchers:
  if any(c.name().lower()=="wsl.exe" for c in p.children(recursive=True)):raise RuntimeError("Concurrent diagnostic running; wait for its results")
 kill_own(watchers)
 active=process_matches("fit_native_lowmem_stage.py",["sft","3"])
 assert active and not (D/"deployment.json").is_file()
 a=D/"attempts/002"
 steps=sum(1 for _ in (a/"training_log.jsonl").open(encoding="utf-8"))
 policy=json.loads(permit.read_text())
 stamp={"status":"non_deployed_throughput_attempt","updates_completed":steps,"decision_utc":datetime.now(timezone.utc).isoformat(),"selection":"Handoff based on elapsed training time and available capacity before any first-epoch validation or test scoring","training_seed":18783,"incoming_sha256":"357f27d145f3bfd73dc896ba04b8f6425e83de8406af4c387840313ad33d9bdf","authorization":policy}
 with (a/"non_deployed_attempt.json").open("x",encoding="utf-8") as f:json.dump(stamp,f,indent=2);f.write("\n")
 print("Retiring native non-deployed attempt",stamp,flush=True)
 kill_own(active)
 with FileLock(str(R/"gpu.lock")):
  assert not process_matches("fit_native_lowmem_stage.py",["sft","3"])
  kill_own(process_matches("supervise_native_ready_stages.py"))
  print("Windows GPU lock acquired, waiting for WSL GPU lock",flush=True)
  job=["wsl.exe","-d","Ubuntu-Recovered","--cd",ROOT,"--exec","flock","/tmp/whisper_18781_gpu.lock",".pilot-venv/bin/python","-Bu","scripts/fit_stage3_wsl_qualified.py"]
  while True:
   result=subprocess.run(job)
   if result.returncode!=75:break
   print("Waiting for enough physical GPU memory; weights untouched",flush=True);time.sleep(15)
  if result.returncode:raise RuntimeError(f"Exclusive WSL fit exited {result.returncode}")
  publish=["wsl.exe","-d","Ubuntu-Recovered","--cd",ROOT,"--exec","/usr/bin/python3","scripts/publish_wsl_sequential_sft3.py"]
  subprocess.run(publish,check=True)
 print("Finished GPU work and selected-checkpoint transfer",flush=True)
 env={**os.environ,"PYTHONUTF8":"1"};env.pop("PYTHONPATH",None)
 with (R/"native-fit-verification.log").open("w",encoding="utf-8") as f:
  subprocess.run([sys.executable,str(R/"project/scripts/verify_sequential_sft_prompt.py")],cwd=R/"project",env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 print("Native independent six-fit verification complete",flush=True)
if __name__=="__main__":main()

