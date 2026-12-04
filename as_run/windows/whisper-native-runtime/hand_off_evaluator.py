"""Swap only the idle study controller at a verified GPU-lock boundary."""
from pathlib import Path
import subprocess,sys,time,os
import psutil
from filelock import FileLock
R=Path(__file__).resolve().parent
worker=R/"project/scripts/redecode_sequential_method_ranking.py"
def old(p):
 try:
  argv=p.cmdline()
  return p.name().lower() in ("python.exe","pythonw.exe") and "--gpu-lock" in argv and "--prioritize-fits" not in argv and any(Path(a).as_posix().lower()==worker.as_posix().lower() for a in argv)
 except (psutil.NoSuchProcess,psutil.AccessDenied):return False
candidates=[p for p in psutil.process_iter() if old(p)]
if not candidates:raise SystemExit("No matching current evaluator controller")
current={p.pid for p in candidates}
print("Waiting to hand off controllers",sorted(current),flush=True)
with FileLock(str(R/"gpu.lock")).acquire(poll_interval=.015):
 for p in candidates:
  if old(p):
   relevant=[c.pid for c in p.children(recursive=True) if c.pid not in current and c.is_running()]
   if relevant:raise RuntimeError(f"Unexpected running subprocesses at GPU lock boundary: {relevant}")
 for p in reversed(candidates):
  if old(p):p.terminate()
 _,alive=psutil.wait_procs(candidates,timeout=12)
 if alive:raise RuntimeError("Former controller failed to release")
print("GPU lock released; stage fits have priority",flush=True)
env=dict(os.environ,PYTHONPATH=str(R/"adapter-packages"),PYTHONUTF8="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4")
primary=R/"project/runs/sequential-method-ranking-18781/primary_target_readout/primary_target_readout.json"
with (R/"eval-controller.log").open("a",encoding="utf8") as l:
 subprocess.run([str(R/"venv/Scripts/python.exe"),"-u",str(worker),"--gpu-lock",str(R/"gpu.lock"),"--audio-ready-dir",str(R/"netcache"),"--prioritize-fits","--primary-ready",str(primary)],check=True,env=env,stdout=l,stderr=subprocess.STDOUT)
