"""Run the frozen sequential comparison using the existing canonical six-split evaluator."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/proposal-sequence-18781"
BASE=ROOT/"models/whisper-small"
DEV=["l2_val_dual","libri_dev_clean","libri_dev_other"]
TEST=["l2_test_dual","libri_test_clean","libri_test_other"]
PILOT=ROOT/"runs/joint-pilot-18781-clean-other"
SOURCES={
 "CSSVD paper":"https://arxiv.org/html/2606.09342v1",
 "Reference implementation":"https://github.com/StevenVdEeckt/pecl-for-asr/tree/9fcfad8d617c4b70491e914a92c9c13c1fff59ae",
}


def dump(path,value):
    t=path.with_suffix(".tmp")
    t.write_text(json.dumps(value,indent=2)+"\n");t.replace(path)


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def execute(args):
    print("Running",*map(str,args),flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)


def eval_dir(folder,checkpoint,datasets,extra=()):
    summary=folder/"summary.json"
    command=["scripts/eval_whisper.py","--model",BASE,"--offline","--device","cuda","--dtype","float16",
             "--batch-size",32,"--datasets",*datasets,"--output-dir",folder,*extra]
    if checkpoint:command+=["--full-checkpoint",checkpoint]
    if (folder/"run_config.json").exists():command.append("--resume")
    if not summary.exists() or json.loads(summary.read_text()).get("status")!="complete":
        execute(command)
    s=json.loads(summary.read_text())
    assert s["status"]=="complete" and set(s["datasets"])==set(datasets)
    assert s["protocol"]["batch_size"]==32 and s["protocol"]["dtype"]=="float16"
    if checkpoint:
        assert s["protocol"]["full_checkpoint_sha256"]["model.safetensors"]==digest(checkpoint/"model.safetensors")
    return str(folder)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frozen={"reference":SOURCES,"conditions":[["Arabic","Hindi"],["Korean","Mandarin"],["Spanish","Vietnamese"]],
      "methods":["lora","fta","cssvd","replay"],"seed":18781,"stage_seeds":[18781,18782,18783],
      "selection":"raw incoming or best epoch on current group validation; all test results for reporting only",
      "canonical_group_file_sha256":digest(ROOT/"data/followup_18781/protocol.json"),
      "lora":{"rank":32,"alpha":64,"dropout":0.05,"update_fractions":[1,1,1]},
      "fta":{"update_fractions":[0.5,1/3,0.25],"include_pretrained_in_average":True},
      "cssvd":{"tail_fraction":0.4,"rank_per_projection":307,"skew_initialization_std":1e-4,
               "rotation":"I - 2 K","update_fractions":[1,0.5,1/3],"recompute_svd_each_stage":True},
      "replay":{"capacity":1000,"target_per_update":16,"replay_per_update":4,"mixture":[.8,.2],"buffer":"nested stable priorities with equal quotas for source and each previous group","update_fractions":[1,1,1]},
      "training":"Full stage data, 3 passes with dropped partial batches; batch 16, LR 2e-5, 100 warmup, attention projections only; source access only in the replay arm",
      "pooled":"Additional CSSVD fit on all target accents under pilot schedule; compare with same-seed native LoRA and globally averaged LoRA",
      "eval":"Canonical greedy float16, batch 32, full development and test sets after every stage; partition predictions by accent pair",
      "trainer_sha256":digest(ROOT/"scripts/proposal_sequence.py"),
      "scheduler_sha256":digest(Path(__file__)),"eval_sha256":digest(ROOT/"scripts/eval_whisper.py")}
    protocol=OUT/"frozen_protocol.json"
    if protocol.exists() and json.loads(protocol.read_text())!=frozen:raise ValueError("Sequential protocol drift")
    dump(protocol,frozen)
    if "--freeze-only" in sys.argv:return
    # All model-selection decisions are local to a training stage. Conduct every fit before opening test outputs.
    for name in ["lora","fta","cssvd","replay"]:
        for stage in [1,2,3]:
            execute(["scripts/proposal_sequence.py","--stage",stage,"--method",name])
    execute(["scripts/proposal_sequence.py","--stage",0,"--method","cssvd"])
    paths={}
    # Match base and confirmed policies to the six-split common evaluator.
    paths["base_dev"]=str(PILOT/"base")
    shared=ROOT/"runs/joint-confirmation-18781-18783/evaluation_paths.json"
    if shared.exists():
        paths["base_test"]=json.loads(shared.read_text())["test"]["base"]
    else:
        paths["base_test"]=eval_dir(OUT/"base-test",None,TEST)
    for name in ["lora","fta","cssvd","replay"]:
        for stage in [1,2,3]:
            d=OUT/name/f"stage{stage}"
            paths[f"{name}_stage{stage}"]=eval_dir(d/"evaluation",d/"merged",DEV+TEST)
    d=OUT/"cssvd/pooled"
    paths["cssvd_pooled"]=eval_dir(d/"evaluation",d/"merged",DEV+TEST)
    paths["pooled_native_lora_dev"]=str(PILOT/"gates-1_1_1")
    paths["pooled_native_lora_test"]=eval_dir(OUT/"pooled-native-lora-test",None,TEST,
        ["--adapter",PILOT/"train-attempt-0001/best","--attention-scales",1,1,1])
    paths["pooled_fta_dev"]=str(PILOT/"gates-0.5_0.5_0.5")
    if shared.exists():
        paths["pooled_fta_test"]=json.loads(shared.read_text())["test"]["seeds"]["18781"]["global"]
    else:
        paths["pooled_fta_test"]=eval_dir(OUT/"pooled-fta-test",None,TEST,
            ["--adapter",PILOT/"train-attempt-0001/best","--attention-scales",.5,.5,.5])
    dump(OUT/"evaluation_paths.json",paths)
    execute(["scripts/score_proposal_sequence.py"])
    print("Sequential experiment complete.",flush=True)

if __name__=="__main__":
    main()
