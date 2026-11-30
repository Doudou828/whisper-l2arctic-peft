"""Bound native driver queries and retire only failed fit workers if CUDA teardown stalls."""
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/sequential_sft_prompt_18781"
FAIL_MARKERS=(b"torch.AcceleratorError: CUDA error",b"CUDA driver initialization failed",b"CUDA error: unknown error")


def bounded_output(cmd,deadline):
    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True)
    try:
        out,_=proc.communicate(timeout=deadline)
        return out.decode(errors="replace").strip() if proc.returncode==0 else None
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.stdout.close()
        # A driver thread in uninterruptible sleep must not keep a project lock.
        return None


def gpu_free():
    raw=bounded_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],6)
    if raw is None:return 0
    try:return int(raw.splitlines()[0])
    except (ValueError,IndexError):return 0


def cuda_health():
    cmd=[str(ROOT/".pilot-venv/bin/python"),"-u","-c","import torch;print(torch.arange(4,device='cuda').sum().item(),flush=True)"]
    return bounded_output(cmd,70)=="6"


def run_fit(cmd,attempt,env):
    path=attempt/"run.log"
    with path.open("w") as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while proc.poll() is None:
            time.sleep(6)
            if not path.stat().st_size:continue
            with path.open("rb") as f:
                f.seek(max(0,path.stat().st_size-6000))
                tail=f.read()
            if any(x in tail for x in FAIL_MARKERS):
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                return 76
        if proc.returncode:
            with path.open("rb") as f:
                f.seek(max(0,path.stat().st_size-6000))
                if any(x in f.read() for x in FAIL_MARKERS):return 76
        return proc.returncode

