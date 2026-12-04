from pathlib import Path
import psutil,subprocess,sys,os
from filelock import FileLock
r=Path(__file__).resolve().parent
with FileLock(str(r/"gpu.lock")):
 old=[]
 for p in psutil.process_iter(["pid","name","cmdline"]):
  try:
   args=p.info["cmdline"] or []
   if p.info["name"].lower()=="python.exe" and any(Path(arg).name=="supervise_native_prompt_sft.py" for arg in args[1:]) and Path(p.cwd()).resolve()==r.resolve():
    old.append(p)
  except (psutil.Error,OSError):pass
 for p in old:
  try:
   print("Stopping idle original scheduler",p.pid,flush=True)
   p.terminate()
  except psutil.NoSuchProcess:pass
 _,live=psutil.wait_procs(old,timeout=5)
 if live:raise RuntimeError("Could not stop previous idle scheduler")
 with (r/"native_ready_stage_controller.log").open("a") as out,(r/"native_ready_stage_controller.err").open("a") as err:
  p=subprocess.Popen([sys.executable,"-u",str(r/"supervise_native_ready_stages.py")],cwd=r,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
  print("Ready-stage scheduler",p.pid,flush=True)
