"""Run the authorized WSL-only three-update diagnostic once safe physical headroom is sustained."""
from collections import deque
from pathlib import Path
import json,os,subprocess,time
import psutil
R=Path(__file__).resolve().parent
ROOT="/home/dfli/18781/whisper_joint_pilot"
LOCAL=R/"project/runs/sequential_sft_prompt_18781/sft/stage3"
LOG=R/"wsl_stage3_probe_gate.jsonl"
def event(status,**d):
    with LOG.open("a",encoding="utf-8") as f:f.write(json.dumps({"time":time.time(),"status":status,**d})+"\n")
def main():
    t0=None;last_print=0
    while not (LOCAL/"deployment.json").exists():
        try:free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=5).splitlines()[0].strip())
        except (subprocess.SubprocessError,ValueError):free=0
        host=psutil.virtual_memory().available/2**20
        if free>=4608 and host>=6144:
            if t0 is None:t0=time.monotonic()
        else:t0=None
        if time.monotonic()-last_print>=60:
            event("gate",free_gpu_mib=free,available_host_mib=host,sustained_seconds=round(time.monotonic()-t0,1) if t0 else 0);last_print=time.monotonic()
        if t0 and time.monotonic()-t0>=20:
            event("launch",free_gpu_mib=free,available_host_mib=host)
            command=["wsl.exe","-d","Ubuntu-Recovered","--cd",ROOT,"--exec","timeout","--kill-after=3","320",".pilot-venv/bin/python","-Bu","scripts/diagnose_final_stage_wsl.py","--gpu"]
            label=R/f"wsl-stage3-probe-{time.time_ns()}.log"
            with label.open("wb") as f:
                code=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=370).returncode
            txt=label.read_text(errors="replace")
            event("return",code=code,log=label.name,tail=txt[-500:])
            if code and any(x in txt for x in ("Capacity changed","Insufficient margin for bounded")):
                t0=None;time.sleep(30);continue
            return
        time.sleep(4)
if __name__=="__main__":main()

