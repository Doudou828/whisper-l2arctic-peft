"""Evaluate the original pooled and all sequential checkpoints in one runtime.

Run from the same Python environment as eval_whisper.py. For migrated studies,
place the archived pooled summaries and the original checkpoints under runs/.
"""
import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from filelock import FileLock
import sequential_deployments as study

ROOT, OUT = study.ROOT, study.OUT
LABELS = {"lora": "lora", "adapter": "bottleneck", "prompt": "prompt", "sft": "sft"}
PATH_FIELDS = {"adapter": "adapter_path", "prompt": "soft_prompt_path", "full": "full_checkpoint_path"}
WEIGHTS = {"full": "model.safetensors", "adapter": "adapter_config.json", "prompt": "soft_prompt.safetensors"}
def archived(method, split):
    label = LABELS[method]+"_100" if method else "base"
    return study.read(study.POOLED/f"{split}_{label}"/"summary.json")

def pooled_spec(method):
    proto = archived(method, "dev")["protocol"]
    kind = {"adapter": "adapter", "lora": "adapter", "sft": "full", "prompt": "prompt"}[method]
    parts = PurePosixPath(proto[PATH_FIELDS[kind]].replace("\\","/")).parts
    name = Path(*parts[parts.index("runs"):])
    hashes = proto[study.FINGERPRINT[kind]]
    if not all((ROOT/name/f).is_file() for f in hashes):
        return None
    return {"method": method, "kind": kind, "checkpoint": name.as_posix(), "hashes": hashes}

def ready_spec(method, stage):
    spec = study.deployed(method, stage)
    if not spec or spec["kind"] == "base":
        return spec
    folder = ROOT/spec["checkpoint"]
    if (folder/"current.json").is_file():
        folder = folder/study.read(folder/"current.json")["snapshot"]
    if not (folder/WEIGHTS[spec["kind"]]).is_file():
        return None
    if method == "lora":
        spec["hashes"] = {"model.safetensors": study.read(study.LORA/f"stage{stage}"/"train_summary.json")["merged_sha256"]}
    return spec

def verify_spec(folder, split, base, spec):
    kind = spec["kind"]
    checkpoint = ROOT/spec["checkpoint"] if kind != "base" else None
    study.verify(folder, split, base, kind, checkpoint)
    if spec.get("hashes"):
        actual = study.read(folder/"summary.json")["protocol"][study.FINGERPRINT[kind]]
        if any(actual.get(name) != sha for name,sha in spec["hashes"].items()):
            raise ValueError(f"Checkpoint differs from the archived selection in {folder}")

def decode(folder, split, spec, baseline, lock_path, bounded_reporting=False, relocated_reporting=False,
           wider_standard_reporting=False):
    summary = folder/"summary.json"
    if summary.exists() and study.read(summary).get("status") == "complete":
        return True
    args = [sys.executable, study.EVAL, "--model", str(ROOT/"models/whisper-small"), "--offline",
            "--device", "cuda", "--dtype", "float16", "--batch-size", "32", "--max-new-tokens", "424",
            "--datasets", *study.SPLITS[split], "--output-dir", str(folder)]
    if spec["kind"] != "base":
        args += [study.FLAGS[spec["kind"]], str(ROOT/spec["checkpoint"]), "--baseline-summary", str(baseline/"summary.json")]
    if (folder/"run_config.json").is_file():
        args.append("--resume")
    log = OUT/(folder.name+".log")
    with FileLock(str(lock_path)):
        if (bounded_reporting or relocated_reporting or wider_standard_reporting) and (OUT/"common_base_dev/summary.json").is_file():
            import bounded_sequential_reporting as reporting
            run_locked = reporting.run_locked
            if wider_standard_reporting:
                from wider_standard_reporting import run_locked
            code=run_locked(args[2:],public_log=log,relocated=relocated_reporting)
            if code==reporting.BUSY:
                return False
            if code:
                raise RuntimeError(f"Reporting child exited {code}: {folder}")
            return True
        query = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True,text=True,timeout=15)
        if query.returncode or int(query.stdout.strip().splitlines()[0]) < 4800:
            return False
        study.status(f"Decoding {folder.name} under common runtime")
        with log.open("a", encoding="utf-8") as output:
            code = subprocess.run(args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
        if code:
            tail=log.read_text(encoding="utf-8",errors="replace")[-3500:]
            if "out of memory" in tail.lower():return False
            raise RuntimeError(f"Decode failed ({folder.name}): {tail}")
    return True

def main(args):
    frozen=study.read(OUT/"frozen_protocol.json")
    checks = [(ROOT/study.EVAL, "evaluator_sha256"), (ROOT/"data/followup_18781/protocol.json","splits_sha256"),
              (study.POOLED/"data_efficiency_results.json","pooled_results_sha256")]
    for path, field in checks:
        if study.digest(path)!=frozen[field]: raise ValueError(f"Changed frozen input: {path}")
    registry=OUT/"evaluation_paths.json"
    paths={"base":{}, "pooled":{m:{} for m in LABELS}, "sequential":{m:{str(s):{} for s in (1,2,3)} for m in LABELS}}
    done={}
    while True:
        available={(m,s):ready_spec(m,s) for m in LABELS for s in (1,2,3)}
        all_fixed=all(study.deployed(m,s) for m in LABELS for s in (1,2,3))
        progressed=False
        for split in (("test","dev") if all_fixed else ("dev",)):
            if args.audio_ready_dir and not (args.audio_ready_dir / (split+"-ready")).is_file(): continue
            native_base=OUT/f"common_base_{split}"
            candidates=[("base", {"kind":"base"},paths["base"],archived(None,split))]
            if split in paths["base"]:
                baseline=study.read(native_base/"summary.json")
                candidates += [(f"pooled_{m}",pooled_spec(m),paths["pooled"][m],baseline) for m in LABELS]
                candidates += [(f"{m}_stage{s}",available[m,s],paths["sequential"][m][str(s)],baseline)
                               for s in (3,1,2) for m in LABELS]
            for name,spec,trail,baseline in candidates:
                if split in trail or not spec: continue
                key=(spec["kind"], spec.get("checkpoint",""), split)
                if key in done:
                    folder=done[key]
                else:
                    folder=OUT/f"common_{name}_{split}"
                    if not decode(folder,split,spec,native_base,args.gpu_lock,args.bounded_reporting,
                                  args.relocated_reporting,args.wider_standard_reporting):
                        time.sleep(20)
                        continue
                    verify_spec(folder,split,baseline,spec)
                    done[key]=folder
                trail[split]=folder.relative_to(ROOT).as_posix()
                study.save(registry,paths)
                study.status(f"Verified {name} {split}")
                progressed=True
                if name=="base":break
                time.sleep(2)
        if all_fixed and all(len(v)==2 for stages in paths["sequential"].values() for v in stages.values()) and all(len(v)==2 for v in paths["pooled"].values()):
            study.save(OUT/"deployments.json",{m:{str(s):study.deployed(m,s) for s in (1,2,3)} for m in LABELS})
            study.status("All conditions verified")
            return
        if not progressed:time.sleep(20)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-lock",type=Path,default=OUT/".gpu.lock")
    parser.add_argument("--bounded-reporting",action="store_true",
                        help="When memory is constrained, qualify and apply a CUDA allocator cap while retaining the fixed decode protocol.")
    parser.add_argument("--relocated-reporting",action="store_true",
                        help="Also allow locally qualified host cache relocation when ordinary and allocator-capped decoding do not fit.")
    parser.add_argument("--wider-standard-reporting",action="store_true",
                        help="After a documented 3,100 MiB allocator OOM on the same output, qualify a 3,650 or 3,800 MiB standard-cache ceiling.")
    parser.add_argument("--audio-ready-dir",type=Path,help="Optional folder containing dev-ready and test-ready files for the complete staged corpora.")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(OUT/".common-evaluation-controller"),timeout=0):
        main(args)
