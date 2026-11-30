"""Run the verified physical-16 recomputation fit with measured native VRAM limits."""
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil
from filelock import FileLock
from guard_native_seqbn_stage3 import HERE, available_mib


def main():
    proof=HERE/"seqbn-stage3-checkpoint-control.log"
    rows=[json.loads(s) for s in proof.read_text().splitlines() if s.startswith("{")]
    assert any(r.get("probe_returncode")==0 and r.get("min_free_mib",0)>=620 for r in rows)
    tested_cap=next(r["cap_mib"] for r in rows if r.get("microbatch")==16 and "cap_mib" in r)
    observed=max(r.get("peak_reserved_mib",0) for r in rows)
    receipt=HERE/"project/runs/sequential_encoder_adapter_18781/stage3/deployment.json"
    lock=FileLock(str(HERE/"gpu.lock"))
    print("Waiting for the shared GPU lock and verified physical-16 headroom",flush=True)
    while not receipt.exists():
        with lock:
            if receipt.is_file():return
            try: free=available_mib()
            except (OSError,ValueError,subprocess.SubprocessError):free=0
            cap=min(tested_cap,free-1200)
            if free<11*1024 and cap>=observed+4:
                print(json.dumps(dict(free_mib=free,cap_mib=cap,observed_reserved_mib=observed)),flush=True)
                proc=subprocess.Popen([sys.executable,"-B","-u",str(HERE/"checkpointed_seqbn_stage3.py"),"--cap",str(cap)])
                minimum=free; low=0
                while proc.poll() is None:
                    time.sleep(1.5)
                    try: now=available_mib()
                    except (OSError,ValueError,subprocess.SubprocessError):now=0
                    minimum=min(minimum,now)
                    low=low+1 if now<620 else 0
                    if low>=2 or now<450:
                        print("GPU headroom watchdog",now,flush=True)
                        try: children=psutil.Process(proc.pid).children(recursive=True)
                        except psutil.NoSuchProcess:children=[]
                        for child in reversed(children):
                            try:child.terminate()
                            except psutil.NoSuchProcess:pass
                        proc.terminate();psutil.wait_procs(children,timeout=5);break
                code=proc.wait(timeout=10)
                print(json.dumps(dict(returncode=code,min_free_mib=minimum)),flush=True)
                if not receipt.is_file():raise SystemExit(code or 1)
                return
        time.sleep(4)


if __name__=="__main__":main()
