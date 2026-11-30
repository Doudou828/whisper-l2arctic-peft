"""Run the frozen native SeqBn stage 3 only after checking physical GPU headroom."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock


HERE = Path(__file__).resolve().parent
LOG = HERE / "seqbn-stage3-capacity.jsonl"


def record(event, **detail):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **detail)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(row, flush=True)


def available_mib():
    output = subprocess.check_output(
        ["nvidia-smi.exe", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )
    return int(output.splitlines()[0].strip())


def main():
    lock = FileLock(str(HERE / "gpu.lock"))
    previous_note = 0.
    record("waiting_for_gpu")
    while True:
        with lock:
            try:
                free = available_mib()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                free = None
                record("telemetry_unavailable", message=str(exc))
            if free is not None and free >= 11 * 1024:
                record("native16_fit_start", free_mib=free, allocator_cap_mib=10240)
                sys.path.insert(0, str(HERE / "project/scripts"))
                import train_sequential_encoder_adapter_windows as trainer
                trainer.train(argparse.Namespace(stage=3, microbatch=16, comparison_batch=32,
                                                 memory_cap_mib=10240))
                record("complete")
                return
            if time.monotonic() - previous_note > 60:
                record("insufficient_native16_headroom", free_mib=free)
                previous_note = time.monotonic()
        time.sleep(8)


if __name__ == "__main__":
    main()
