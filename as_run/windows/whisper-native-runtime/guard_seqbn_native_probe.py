"""Probe an alternate optimizer microbatch under the shared native GPU lock."""
import json
import subprocess
import sys
import time

import psutil
from filelock import FileLock
from guard_native_seqbn_stage3 import HERE, available_mib


def main():
    checkpoint = "--checkpoint-full-batch" in sys.argv[1:]
    offload = "--host-offload" in sys.argv[1:]
    lock = FileLock(str(HERE/"gpu.lock"))
    while True:
        with lock:
            try:
                free = available_mib()
            except (OSError, ValueError, subprocess.SubprocessError):
                free = 0
            if (HERE/"project/runs/sequential_encoder_adapter_18781/stage3/deployment.json").is_file() or free >= (5102 if offload else 11*1024):
                print("Native16 has ample capacity or is done; no probe required.", flush=True)
                return
            threshold = 6250 if checkpoint else 4200 if offload else 3100
            if free >= threshold and (not offload or psutil.virtual_memory().available>=8*2**30):
                cap = min(7100,free - 1250)
                microbatch = 16 if checkpoint or offload else 4 if cap >= 4000 else 2 if cap >= 2400 else 1
                print(json.dumps(dict(free_mib=free, cap_mib=cap, microbatch=microbatch, validation_batch=32)), flush=True)
                worker = ([str(HERE/"probe_offloaded_seqbn_stage3.py"),"--cap",str(cap)] if offload else
                          [str(HERE/"probe_seqbn_native_capacity.py"),"--microbatch",str(microbatch),"--cap",str(cap),"--val-batch","32",
                           *(["--checkpoint-full-batch"] if checkpoint else [])])
                proc = subprocess.Popen([sys.executable,"-B","-u",*worker])
                low=0
                minimum=free
                while proc.poll() is None:
                    time.sleep(.7)
                    try:
                        now = available_mib()
                    except (OSError, ValueError, subprocess.SubprocessError):
                        now = 0
                    minimum = min(minimum,now)
                    low=low+1 if now<620 else 0
                    if low>=2 or now<450 or (offload and psutil.virtual_memory().available<1800*2**20):
                        print("Low-memory/interrupted-GPU telemetry safeguard",now,flush=True)
                        try:
                            children=psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:
                            children=[]
                        for child in children:
                            try: child.terminate()
                            except psutil.NoSuchProcess: pass
                        proc.terminate()
                        psutil.wait_procs(children,timeout=5)
                        break
                code=proc.wait(timeout=15)
                print(json.dumps(dict(probe_returncode=code, min_free_mib=minimum)),flush=True)
                return
        time.sleep(9)


if __name__=="__main__":
    main()
