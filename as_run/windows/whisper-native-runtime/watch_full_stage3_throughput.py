"""Implement the predeclared stage-3 runtime choice using only update counts over a three-minute wall-clock window."""
from pathlib import Path
from datetime import datetime,timezone
import json,os,sys,time,subprocess
import psutil
from filelock import FileLock
R=Path(__file__).resolve().parent
D=R/"project/runs/sequential_sft_prompt_18781/sft/stage3"
A=D/"attempts/001"
LOG=A/"training_log.jsonl"
def now():return datetime.now(timezone.utc).isoformat()
def write(p,data):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(data,indent=2)+"\n");t.replace(p)
def step():
    with LOG.open("rb") as f:
        f.seek(max(0,LOG.stat().st_size-1000)); r=json.loads(f.read().splitlines()[-1])
    return r["epoch"],r["step"]
def trainers():
    found=[]
    for p in psutil.process_iter(["pid","name","cmdline"]):
        try:
            args=p.info["cmdline"] or []
            if p.info["name"].lower()!="python.exe":continue
            if len(args)<4 or args[-2:]!=["sft","3"] or Path(args[-3]).name!="fit_native_frozen_stage.py":continue
            if Path(p.cwd()).resolve()!=(R/"project").resolve():continue
            found.append(p)
        except psutil.Error:pass
    return found

def main():
    start=time.monotonic()
    epoch,n=step()
    policy={"declared_utc":now(),"initial_step":n,"initial_epoch":epoch,"window_seconds":180,"switch_if_mean_seconds_per_completed_update_at_least":15,"condition":"Only before the first epoch evaluation and only on a live ordinary SFT stage-3 fit; disregard validation outcomes."}
    write(A/"throughput_timing_plan.json",policy)
    time.sleep(180)
    elapsed=time.monotonic()-start
    e,m=step();delta=m-n
    s=elapsed/delta if delta else None
    eligible=e==1 and m<193 and not (A/"validation_epoch_1").exists() and not (D/"deployment.json").exists() and bool(trainers())
    switch=eligible and (s is None or s>=15)
    result={**policy,"decision_utc":now(),"final_step":m,"final_epoch":e,"elapsed_seconds":elapsed,"new_updates":delta,"observed_seconds_per_update":s,"before_first_epoch_evaluation":eligible,"decision":"switch_to_verified_offload" if switch else "retain_ordinary"}
    write(R/"sft_stage3_execution_route.json",result)
    write(A/"throughput_decision.json",result)
    print(result,flush=True)
    if not switch:return
    active=trainers()
    assert active and not (D/"deployment.json").exists()
    # The stage worker belongs to the synchronous Windows scheduler, which currently owns gpu.lock.
    owner=None
    for p in active:
        for parent in p.parents():
            try:
                if any(Path(a).name=="supervise_native_ready_stages.py" for a in parent.cmdline()[1:]):
                    owner=parent;break
            except psutil.Error:pass
    if owner is None:raise RuntimeError("Cannot establish active project supervisor")
    guard={**result,"status":"non_deployed_throughput_attempt","incoming_weights":"Identical published stage-2 checkpoint; clean replay required","worker_pids":[p.pid for p in active],"supervisor_pid":owner.pid}
    write(A/"non_deployed_attempt.json",guard)
    # Retire only this trainer process tree. Its parent supervises a synchronous child and releases gpu.lock on exit.
    for p in sorted(active,key=lambda x:len(x.parents()),reverse=True):
        try:p.terminate()
        except psutil.NoSuchProcess:pass
    _,live=psutil.wait_procs(active,timeout=15)
    if live:raise RuntimeError("Could not retire our obsolete worker")
    with FileLock(str(R/"gpu.lock")):
        assert not trainers() and not (D/"deployment.json").exists()
        # Any surviving scheduler is now idle under our exclusive GPU lock.
        for p in psutil.process_iter(["name","cmdline"]):
            try:
                if p.info["name"].lower()=="python.exe" and any(Path(a).name=="supervise_native_ready_stages.py" for a in (p.info["cmdline"] or [])[1:]) and p.cwd()==str(R):p.terminate()
            except psutil.Error:pass
        with (R/"native_ready_stage_controller_03.log").open("a") as out,(R/"native_ready_stage_controller_03.err").open("a") as err:
            p=subprocess.Popen([sys.executable,"-u",str(R/"supervise_native_ready_stages.py")],cwd=R,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            print("Queued frozen memory route",p.pid,flush=True)
if __name__=="__main__":main()

