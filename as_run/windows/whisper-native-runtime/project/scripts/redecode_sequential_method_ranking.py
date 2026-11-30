"""Evaluate the original pooled and all sequential checkpoints in one runtime.

Run from the same Python environment as eval_whisper.py. For migrated studies,
place the archived pooled summaries and the original checkpoints under runs/.
"""
import argparse
from pathlib import Path, PurePosixPath
import sys
import time

from filelock import FileLock
import run_sequential_method_ranking as study

ROOT, OUT = study.ROOT, study.OUT
sys.path.insert(0,str(ROOT.parent))
import native_bounded_reporting as reporting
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

def decode(folder, split, spec, baseline, lock_path):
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
        code=reporting.run_locked([str(x) for x in args[2:]],public_log=log)
    if code==reporting.BUSY:return False
    if code:raise RuntimeError(f"Unexpected reporting exit {code} for {folder}")
    return True


def restore_verified(paths,done):
    for split in ("dev","test"):
        basepath=paths["base"].get(split)
        if not basepath:continue
        base=ROOT/basepath
        verify_spec(base,split,archived(None,split),{"kind":"base"})
        done[("base","",split)]=base
        baseline=study.read(base/"summary.json")
        for method in LABELS:
            candidates=[(paths["pooled"][method].get(split),lambda m=method:pooled_spec(m))]
            candidates.extend((paths["sequential"][method][str(s)].get(split),lambda m=method,s=s:ready_spec(m,s)) for s in (1,2,3))
            for rel,describe in candidates:
                if not rel:continue
                spec=describe()
                if not spec:raise ValueError(f"Previously registered fit is missing: {rel}")
                verify_spec(ROOT/rel,split,baseline,spec)
                done[(spec["kind"],spec.get("checkpoint",""),split)]=ROOT/rel

def main(args):
    frozen=study.read(OUT/"frozen_protocol.json")
    checks = [(ROOT/study.EVAL, "evaluator_sha256"), (ROOT/"data/followup_18781/protocol.json","splits_sha256"),
              (study.POOLED/"data_efficiency_results.json","pooled_results_sha256")]
    for path, field in checks:
        if study.digest(path)!=frozen[field]: raise ValueError(f"Changed frozen input: {path}")
    registry=OUT/"evaluation_paths.json"
    paths={"base":{}, "pooled":{m:{} for m in LABELS}, "sequential":{m:{str(s):{} for s in (1,2,3)} for m in LABELS}}
    done={}
    if registry.is_file():
        paths=study.read(registry)
        restore_verified(paths,done)
    study.status(f"Native capacity-aware reporter ready with {len(done)} verified existing results.")
    while True:
        available={(m,s):ready_spec(m,s) for m in LABELS for s in (1,2,3)}
        all_fixed=all(study.deployed(m,s) for m in LABELS for s in (1,2,3))
        if args.prioritize_fits and not all_fixed:
            time.sleep(20)
            continue
        if args.primary_ready and not args.primary_ready.is_file():
            time.sleep(20)
            continue
        progressed=False
        primary_tests_pending = all_fixed and any(
            "test" not in trail for m in LABELS
            for trail in (paths["pooled"][m], paths["sequential"][m]["3"])
        )
        splits = ("test",) if primary_tests_pending else (("test","dev") if all_fixed else ("dev",))
        for split in splits:
            if args.audio_ready_dir and not (args.audio_ready_dir / (split+"-ready")).is_file(): continue
            native_base=OUT/f"common_base_{split}"
            candidates=[("base", {"kind":"base"},paths["base"],archived(None,split))]
            if split in paths["base"]:
                baseline=study.read(native_base/"summary.json")
                candidates += [(f"pooled_{m}",pooled_spec(m),paths["pooled"][m],baseline) for m in LABELS]
                candidates += [(f"{m}_stage{s}",available[m,s],paths["sequential"][m][str(s)],baseline)
                               for s in ((3,) if primary_tests_pending else (3,1,2)) for m in LABELS]
            for name,spec,trail,baseline in candidates:
                if split in trail or not spec: continue
                key=(spec["kind"], spec.get("checkpoint",""), split)
                if key in done:
                    folder=done[key]
                else:
                    folder=OUT/f"common_{name}_{split}"
                    if not decode(folder,split,spec,native_base,args.gpu_lock):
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
    parser.add_argument("--gpu-lock",type=Path,required=True)
    parser.add_argument("--audio-ready-dir",type=Path,help="Optional folder containing dev-ready and test-ready files for the complete staged corpora.")
    parser.add_argument("--prioritize-fits",action="store_true",help="Give pending stage fits exclusive priority over common decoding.")
    parser.add_argument("--primary-ready",type=Path,help="Optional primary endpoint readout to await before the full reporting sweep.")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with FileLock(str(OUT/".common-evaluation-controller"),timeout=0):
        main(args)
