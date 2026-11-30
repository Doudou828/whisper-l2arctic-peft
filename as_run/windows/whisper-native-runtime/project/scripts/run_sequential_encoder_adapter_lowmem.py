"""Run remaining SeqBn stages with bounded CUDA memory and validation-batch sensitivity checks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
import train_sequential_encoder_adapter as native
from seqbn_gpu_telemetry import free_mib

OUT = native.OUT
RESOURCE_SPEC = OUT / "low_memory_protocol.json"
# The thresholds include the allocator cap and CUDA allocations outside it.
LOW_SHAPES = [(3520, 2, 2400), (3350, 1, 1980)]
DRIVER_FLOOR_MIB = 620


def run_fit(stage, microbatch, cap):
    real_save = native.save_json
    comparisons = []
    native.VAL_BATCH = 4

    def validation(model, processor, rows):
        native.release()
        normalize = native.make_normalizer(processor.tokenizer)
        scores = [native.evaluate(model,processor,normalize,rows,b,4)[0] for b in (4,8)]
        comparisons.append(scores)
        print(f"Stage {stage}: validation batches 4/8 {scores[0]:.4f}% / {scores[1]:.4f}%",flush=True)
        return scores[0]

    def save(path, value):
        if path.name == "deployment.json":
            pairs = comparisons[:]
            if value["incoming_kind"]=="base":
                pairs.pop(1)  # diagnostic-only random initialization
            evaluations = value["validation"]
            assert len(evaluations)==len(pairs)==4
            assert all(e["val_wer"]==p[0] for e,p in zip(evaluations,pairs))
            primary = min(range(4),key=lambda i:pairs[i][0])
            secondary = min(range(4),key=lambda i:pairs[i][1])
            assert value["best_step"]==evaluations[primary]["step"]
            value["validation_batch_check"] = {
                "primary_batch":4, "larger_batch":8, "group_rows":value["validation_rows"],
                "all_current_validation_recordings":True,
                "scores":[dict(epoch=e["epoch"],step=e["step"],batch4=p[0],batch8=p[1]) for e,p in zip(evaluations,pairs)],
                "best_step_batch4":evaluations[primary]["step"],"best_step_batch8":evaluations[secondary]["step"],
                "same_selection":primary==secondary, "max_absolute_wer_delta_pp":max(abs(a-b) for a,b in pairs)}
            value["resource_amendment"] = str(RESOURCE_SPEC.relative_to(native.ROOT))
        real_save(path,value)

    native.val_score = validation
    native.save_json = save
    native.fit(stage,microbatch,cap)


def run_guarded(stage, micro, cap, attempt):
    start=time.monotonic()
    cmd = [sys.executable,"-u",str(Path(__file__)),"--fit-stage",str(stage),"--microbatch",str(micro),"--cap",str(cap)]
    child=subprocess.Popen(cmd,start_new_session=True)
    low=None; consecutive_low=0; consecutive_unknown=0; aborted=False
    while child.poll() is None:
        free=free_mib()
        if free is None:
            consecutive_unknown+=1
        else:
            consecutive_unknown=0
            low=free if low is None else min(low,free)
            consecutive_low=consecutive_low+1 if free<DRIVER_FLOOR_MIB else 0
        if consecutive_low>=2 or (free is not None and free<450) or consecutive_unknown>=3:
            # This process group contains only our child and its CPU DataLoader workers.
            print(f"Own stage {stage} child stopped for driver headroom ({free} MiB)",flush=True)
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    raise RuntimeError(f"Our child PID {child.pid} did not exit under driver pressure; GPU lock will be released")
            aborted=True
            break
        time.sleep(.5)
    elapsed=time.monotonic()-start
    record=dict(stage=stage,attempt=attempt,microbatch=micro,cap_mib=cap,lowest_observed_driver_free_mib=low,
                stopped_for_headroom=aborted,exit_code=child.returncode,seconds=elapsed)
    with (OUT/"resource_attempts.jsonl").open("a") as handle:
        print(json.dumps(record),file=handle)
    return record


def amend():
    spec=dict(scope="Resource amendment for stages 2 and 3 only. Stage 1 is sealed.",
              stage1_deployment_sha256=native.digest(OUT/"stage1/deployment.json"),
              original_protocol_sha256=native.digest(OUT/"frozen_protocol.json"),
              original_implementation_sha256=native.digest(Path(native.__file__)),
              amended_implementation_sha256=native.digest(Path(__file__)),
              optimizer="same AdamW steps, hyperparameters, and 16-target token-weighted objective",
              target_order="original verified LoRA trace; drop incomplete last batch",
              memory_shapes=[dict(minimum_driver_free_mib=n,physical_batch=m,allocator_cap_mib=c) for n,m,c in LOW_SHAPES],
              validation="All current-group recordings scored at BF16 batch 4 and batch 8 for incoming and all three epochs. Select lowest batch-4 current-group WER with earliest tie; record all batch-8 scores and any selection change.",
              telemetry_timeout_seconds=3, telemetry_sha256=native.digest(Path(__file__).with_name("seqbn_gpu_telemetry.py")),
              driver_headroom_floor_mib=DRIVER_FLOOR_MIB)
    if RESOURCE_SPEC.exists():
        assert native.load_json(RESOURCE_SPEC)==spec
    else:
        native.save_json(RESOURCE_SPEC,spec)


def supervise():
    with native.private_lock():
        amend()
        for stage in (2,3):
            folder=OUT/f"stage{stage}"
            deployed=folder/"deployment.json"
            attempt=0
            if deployed.exists():
                j=native.load_json(deployed)
                assert all(native.digest(native.ROOT/j['checkpoint']/k)==v for k,v in j['selected_checkpoint_hashes'].items())
                continue
            retries={1:0,2:0}
            while not deployed.exists():
                print(f"Stage {stage} waiting for shared GPU lock",flush=True)
                with open("/tmp/whisper_18781_gpu.lock","a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    free=free_mib()
                    choice=next(((m,c) for threshold,m,c in LOW_SHAPES if free is not None and free>=threshold+200*retries[m]),None)
                    if choice:
                        m,c=choice
                        attempt+=1
                        if folder.exists():
                            archives=OUT/"interrupted_attempts"
                            archives.mkdir(exist_ok=True)
                            folder.rename(archives/f"stage{stage}-{time.time_ns()}")
                        print(f"Stage {stage} attempt {attempt}, {free} MiB free, physical/effective {m}/16, cap {c} MiB",flush=True)
                        rec=run_guarded(stage,m,c,attempt)
                        if rec["exit_code"]==0:
                            assert deployed.exists()
                            print(f"Stage {stage} deployment complete",flush=True)
                            break
                        if not rec['stopped_for_headroom']:
                            raise RuntimeError(f"Stage {stage} failed with code {rec['exit_code']}; diagnose before retry")
                        retries[m]+=1
                    else:
                        print(f"Stage {stage} waiting for safe driver headroom, {free} MiB free",flush=True)
                time.sleep(25)
    print("Remaining encoder adapter stages complete",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-stage",type=int,choices=[2,3])
    ap.add_argument("--microbatch",type=int,choices=[1,2])
    ap.add_argument("--cap",type=int)
    a=ap.parse_args()
    if a.fit_stage:
        run_fit(a.fit_stage,a.microbatch,a.cap)
    else:
        supervise()

