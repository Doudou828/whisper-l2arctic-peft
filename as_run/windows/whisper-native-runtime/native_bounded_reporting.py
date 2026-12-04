"""Capacity-aware entrypoint for the frozen native FP16 Whisper reporting evaluator."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"
EVAL = PROJECT / "scripts/eval_whisper.py"
STUDY = PROJECT / "runs/sequential-method-ranking-18781"
BASE_DEV = STUDY / "common_base_dev"
HISTORY = HERE / "reporting_capacity"
COHORTS = ("l2_val_dual", "libri_dev_clean", "libri_dev_other")
COUNT_KEYS = ("hits", "substitutions", "deletions", "insertions")
PARITY_KEYS = ("id", "reference_normalized", "hypothesis_normalized", "generation_limit_reached", *COUNT_KEYS)
MARGIN = 650
ORDINARY = math.ceil(4.8 * 1024)
PREFIX = 96
BUSY = 75
ALLOC_CONF = "garbage_collection_threshold:0.68,expandable_segments:True"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def free_mib():
    out = subprocess.check_output(["nvidia-smi.exe", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                  text=True, timeout=3, stderr=subprocess.DEVNULL)
    return int(out.splitlines()[0].strip())


def profile():
    frozen = read(STUDY / "frozen_protocol.json")
    assert sha(EVAL) == frozen["evaluator_sha256"]
    peaks = {name: read(BASE_DEV / f"{name}.metrics.json")["cuda_peak_allocated_bytes_this_session"] / 2**20 for name in COHORTS}
    signature = {"evaluator_sha256": sha(EVAL), "base_protocol_sha256": sha(BASE_DEV / "run_config.json"),
                 "reference_prediction_sha256": {n: sha(BASE_DEV / f"{n}.predictions.jsonl") for n in COHORTS},
                 "interpreter": str(Path(sys.executable).resolve()), "allocator": ALLOC_CONF, "prefix_rows_per_set": PREFIX,
                 "baseline_environment": read(BASE_DEV/"summary.json")["environment"]}
    return peaks, signature


def plan(free, peaks, forced=None):
    if forced is None and free >= ORDINARY:
        return "ordinary", None
    cap = min(3100, free - MARGIN, forced if forced is not None else 3100)
    # Additional allocator space above the largest observed live tensor footprint.
    if cap < math.ceil(max(peaks.values())) + 32:
        return "defer", None
    return "bounded", cap


def fixed_args(args, qualification=False):
    def value(*names, default=None):
        found = [args[i+1] for i,k in enumerate(args[:-1]) if k in names]
        return found[-1] if found else default
    assert value("--device")=="cuda" and value("--dtype")=="float16" and int(value("--batch-size","--batch_size"))==32
    assert int(value("--max-new-tokens"))==424 and int(value("--num-beams","--num_beams",default="1"))==1
    assert value("--normalizer",default="english")=="english" and "--offline" in args
    assert (value("--max-samples","--max_samples") is None) == (not qualification)
    dest = Path(value("--output-dir","--out_dir"))
    return dest if dest.is_absolute() else PROJECT/dest


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def complete_boundary(rows, finished, batch=32):
    """Last original batch edge in a valid prefix; long recordings form singleton batches."""
    i = end = shorts = 0
    while i < finished:
        if rows[i]:
            end, shorts = i+1, 0
        else:
            shorts += 1
            if shorts == batch:
                end, shorts = i+1, 0
        i += 1
    if i==len(rows) or (i<len(rows) and rows[i]):
        end=i
    return end


def prepare_resume(folder, archive):
    """Keep complete original batches and archive any partial final batch before replay."""
    config = folder / "run_config.json"
    if not config.is_file(): return False
    protocol = read(config)["protocol"]
    for cohort, manifest in protocol["manifests"].items():
        file = folder / f"{cohort}.predictions.jsonl"
        if not file.exists() or (folder/f"{cohort}.metrics.json").exists(): continue
        truth = records(PROJECT / "data" / manifest["file"])[:manifest["selected_utterances"]]
        original = file.read_bytes(); lines=original.splitlines(keepends=True); valid=[]
        for i,line in enumerate(lines):
            try: row=json.loads(line)
            except (ValueError,UnicodeDecodeError):
                if i==len(lines)-1: break
                raise
            if i>=len(truth) or row["id"]!=truth[i]["id"] or row["reference"]!=truth[i]["text"]:
                raise ValueError(f"Invalid completed prefix at {file}, row {i+1}")
            valid.append(row)
        # Exact duration from recorded audio, including any sample-rate conversion.
        long_flags = [r["duration_seconds"]>30 for r in valid]
        if len(valid)<len(truth):
            import soundfile
            info=soundfile.info(str(PROJECT/truth[len(valid)]["audio"]))
            long_flags.append(info.frames>30*info.samplerate)
        end=complete_boundary(long_flags,len(valid))
        boundary=sum(len(line) for line in lines[:end])
        if boundary<len(original):
            archive.mkdir(parents=True,exist_ok=True)
            (archive/f"{cohort}.replayed-tail.bin").write_bytes(original[boundary:])
            with file.open("r+b") as out:out.truncate(boundary)
        elif valid and not original.endswith(b"\n"):
            with file.open("ab") as out:out.write(b"\n")
    return True


def child(cap, args, receipt):
    if cap:
        import torch
        torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    sys.argv=[str(EVAL),*args]
    sys.path.insert(0,str(EVAL.parent))
    try:
        runpy.run_path(str(EVAL),run_name="__main__")
    except BaseException as exc:
        save(receipt,{"type":type(exc).__name__,"message":str(exc)})
        raise


def stop_owned(proc):
    import psutil
    try: descendants=psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:descendants=[]
    for item in reversed(descendants):
        try:item.terminate()
        except psutil.NoSuchProcess:pass
    if proc.poll() is None:proc.terminate()
    _,alive=psutil.wait_procs(descendants,timeout=3)
    for item in alive:
        try:item.kill()
        except psutil.NoSuchProcess:pass
    proc.wait(timeout=5)


def attempt(args, cap, free, label, qualification=False, public_log=None, worker_file=None, mode_name=None):
    folder = fixed_args(args,qualification)
    task = HISTORY / "attempts" / f"{time.time_ns()}-{label}"
    task.mkdir(parents=True,exist_ok=False)
    args=list(args)
    if prepare_resume(folder,task) and "--resume" not in args:args.append("--resume")
    def row_counts():
        counts={}
        for file in folder.glob("*.predictions.jsonl"):
            lines=file.read_bytes().splitlines()
            if lines:
                try:json.loads(lines[-1])
                except (ValueError,UnicodeDecodeError):lines.pop()
            counts[file.name]=len(lines)
        return counts
    initial_rows=row_counts() if mode_name=="cross-kv-offload" else None
    log=Path(public_log) if public_log is not None else task/"eval.log"
    error=task/"error.json"; env=dict(os.environ)
    # Use exactly the overlay that produced the native common baseline, including
    # when invoked from a plain desktop shell outside the existing controllers.
    overlay=str(HERE/"adapter-packages")
    env["PYTHONPATH"]=os.pathsep.join([overlay,*[s for s in env.get("PYTHONPATH","").split(os.pathsep) if s and s!=overlay]])
    env.update(PYTHONUTF8="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4")
    if cap:env["PYTORCH_CUDA_ALLOC_CONF"]=ALLOC_CONF
    # Keep the invoking controller's package overlay and frozen model configuration.
    command=([sys.executable,"-B","-u",str(Path(worker_file or __file__).resolve()),"_worker",str(cap),str(error),*args] if cap
             else [sys.executable,str(EVAL),*args])
    print(f"Native reporting {label}: allocator {cap or 'ordinary'}, {free} MiB free; {log}",flush=True)
    minimum=free;priorities=[];missing=0;reason=None
    roomy=0; host_low=0
    offset=log.stat().st_size if log.is_file() else 0
    with log.open("ab") as stream:
        proc=subprocess.Popen(command,cwd=PROJECT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(.7)
            if not cap:continue
            try:
                now=free_mib();missing=0
            except (subprocess.SubprocessError,OSError,ValueError,IndexError):
                missing+=1
                if missing<3:continue
                reason="telemetry unavailable";stop_owned(proc);break
            minimum=min(minimum,now);priorities=(priorities+[now])[-2:]
            if mode_name=="cross-kv-offload":
                import psutil
                host_low=host_low+1 if psutil.virtual_memory().available<3000*2**20 else 0
                if host_low>=2:reason="host memory pressure";stop_owned(proc);break
                roomy=roomy+1 if now>=3500 else 0
                if roomy==3:(task/"yield-to-ordinary").touch()
            if now<450 or (len(priorities)==2 and max(priorities)<600):
                reason="physical headroom watchdog";stop_owned(proc);break
        code=proc.wait()
    issue=read(error) if error.exists() else {}
    with log.open("rb") as stream:
        stream.seek(max(offset,log.stat().st_size-16000));tail=stream.read().decode(errors="replace")
    text=(issue.get("message","")+" "+tail).lower()
    recoverable=reason is not None or any(x in text for x in ("reporting capacity recovered","out of memory", "cuda error: unknown error", "cuda initialization", "cuda driver error"))
    info={"output":str(folder),"mode":mode_name or ("bounded" if cap else "ordinary"),"cap_mib":cap,"free_start_mib":free,
          "minimum_sampled_driver_free_mib":minimum if cap else None,"returncode":code,"note":reason,"error":issue,"log":str(log)}
    traffic_file=task/"cache-activity.json"
    if mode_name=="cross-kv-offload":
        info["initial_completed_rows"]=initial_rows
        info["final_completed_rows"]=row_counts()
        if traffic_file.exists():info["cache_activity"]=read(traffic_file)
    save(task/"attempt.json",info)
    if code or reason:
        print(f"Reporting child returned {code}: {reason or issue}; {log}",flush=True)
        if recoverable:return BUSY, info
        raise RuntimeError(f"Evaluation failed; see {log}")
    return 0, info


def qualification(cap, free, signature):
    qual=HISTORY/"qualification";qual.mkdir(parents=True,exist_ok=True)
    matching=[]
    for file in sorted(qual.glob("verified-*.json")):
        rec=read(file)
        if rec["signature"]==signature and rec["cap_mib"]<=cap:matching.append(rec)
    if matching:
        return 0 if any(free>=rec["measured_physical_footprint_mib"]+MARGIN for rec in matching) else BUSY
    folder=qual/f"cap-{cap}"/str(time.time_ns())
    args=["--model",str(PROJECT/"models/whisper-small"),"--offline","--device","cuda","--dtype","float16","--batch-size","32",
          "--max-new-tokens","424","--num-beams","1","--datasets",*COHORTS,"--max-samples",str(PREFIX),"--output-dir",str(folder)]
    code,info=attempt(args,cap,free,"qualification",True)
    if code:
        save(qual/"last_capacity_failure.json",dict(signature=signature,cap_mib=cap,free_mib=free,time=time.time()))
        return code
    completed=read(folder/"summary.json")
    if completed["environment"]!=signature["baseline_environment"]:raise RuntimeError("Native evaluator environment differs from the complete baseline")
    audits={}
    for name in COHORTS:
        truth=records(BASE_DEV/f"{name}.predictions.jsonl");got=records(folder/f"{name}.predictions.jsonl")
        if len(got)!=PREFIX or complete_boundary([r["duration_seconds"]>30 for r in truth],PREFIX)!=PREFIX:
            raise ValueError(f"Incomplete physical batch prefix in {name}")
        for a,b in zip(truth,got):
            if any(a[k]!=b[k] for k in PARITY_KEYS):raise ValueError(f"Capped qualification differs at {name}/{a['id']}")
        audits[name]={"recordings":len(got),"exact_transcript_flag_count_matches":len(got),
                      "words":sum(len(v["reference_normalized"].split()) for v in got),
                      "word_errors":sum(sum(v[k] for k in COUNT_KEYS[1:]) for v in got),
                      "cuda_peak_allocated_mib":read(folder/f"{name}.metrics.json")["cuda_peak_allocated_bytes_this_session"]/2**20}
    info.update(signature=signature,prefix_results=audits,measured_physical_footprint_mib=max(0,free-info["minimum_sampled_driver_free_mib"]))
    save(qual/f"verified-{cap}-{time.time_ns()}.json",info)
    print(f"Verified all {PREFIX*len(COHORTS)} native development transcripts, warning flags and word counts.",flush=True)
    return 0 if info["minimum_sampled_driver_free_mib"]>=MARGIN else BUSY


def run_locked(args=None, *, qualify_only=False, force_cap=None, public_log=None):
    """Caller owns the shared Windows GPU lock. Return 75 to release and requeue."""
    peaks,signature=profile()
    try:free=free_mib()
    except (subprocess.SubprocessError,OSError,ValueError,IndexError):return BUSY
    mode,cap=plan(free,peaks,force_cap)
    def offload_if_eligible(refresh=False):
        enabled=HISTORY/"enable-qualified-cross-cache.json"
        if qualify_only or not enabled.is_file():return BUSY
        try:current=free_mib() if refresh else free
        except (subprocess.SubprocessError,OSError,ValueError,IndexError):return BUSY
        if current>=ORDINARY:return BUSY
        from native_offloaded_reporting_probe import run_scientific_locked
        return run_scientific_locked(args,current,public_log,read(enabled))
    if mode=="defer":return offload_if_eligible()
    if mode=="bounded":
        previous=HISTORY/"qualification/last_capacity_failure.json"
        if previous.exists():
            failure=read(previous)
            if (failure["signature"]==signature and cap<=failure["cap_mib"] and free<failure["free_mib"]+64
                    and time.time()-failure["time"]<120):return offload_if_eligible()
        code=qualification(cap,free,signature)
        if code:return offload_if_eligible(refresh=True) if code==BUSY else code
        if not qualify_only:
            try:current=free_mib()
            except (subprocess.SubprocessError,OSError,ValueError,IndexError):return BUSY
            if current<cap+MARGIN:return offload_if_eligible(refresh=True)
            free=current
    if qualify_only:
        if mode=="ordinary":print("Ordinary capacity. Use --force-cap to qualify a bounded route.",flush=True)
        return 0
    output=fixed_args(args).resolve()
    key=hashlib.sha256(str(output).encode()).hexdigest()
    failure_file=HISTORY/"retry"/(key+".json")
    if failure_file.exists():
        last=read(failure_file)
        if (last["mode"]==mode and (cap or 0)<=(last["cap"] or 0) and free<last["free_mib"]+64
                and time.time()-last["time"]<120):return offload_if_eligible() if mode=="bounded" else BUSY
    code,_=attempt(args,cap,free,"decode",public_log=public_log)
    if code==BUSY:
        save(failure_file,dict(mode=mode,cap=cap,free_mib=free,time=time.time(),output=str(output)))
        if mode=="bounded":return offload_if_eligible(refresh=True)
    return code


def main():
    if len(sys.argv)>1 and sys.argv[1]=="_worker":
        child(int(sys.argv[2]),sys.argv[4:],Path(sys.argv[3]));return 0
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",action="store_true",help="CPU-only policy and frozen-input check")
    parser.add_argument("--free-mib",type=int,default=3160,help="For --plan only")
    parser.add_argument("--qualify",action="store_true")
    parser.add_argument("--force-cap",type=int,help="Qualify a bounded cap even on a roomy GPU")
    parser.add_argument("--lock-held",action="store_true",help="Caller already holds whisper-native-runtime/gpu.lock")
    parser.add_argument("--wait",action="store_true",help="Release and retry after capacity/OOM; standalone mode only")
    parser.add_argument("eval_args",nargs=argparse.REMAINDER)
    options=parser.parse_args();args=options.eval_args
    if args and args[0]=="--":args=args[1:]
    if options.plan:
        peaks,_=profile(); print(json.dumps({"peaks_mib":peaks,"at_free_mib":options.free_mib,
          "route":plan(options.free_mib,peaks,options.force_cap),"ordinary_threshold_mib":ORDINARY,"driver_margin_mib":MARGIN,
          "qualification_rows":{n:PREFIX for n in COHORTS}},indent=2));return 0
    if options.force_cap and not options.qualify:parser.error("--force-cap is a qualification-only option")
    if options.lock_held and options.wait:parser.error("The outer lock owner must release and requeue")
    if not options.qualify:fixed_args(args)
    from filelock import FileLock
    while True:
        with (nullcontext() if options.lock_held else FileLock(str(HERE/"gpu.lock"))):
            code=run_locked(args,qualify_only=options.qualify,force_cap=options.force_cap)
        if code!=BUSY or not options.wait:return code
        time.sleep(30)


if __name__=="__main__":raise SystemExit(main())
