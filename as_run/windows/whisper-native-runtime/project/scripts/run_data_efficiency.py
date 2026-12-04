"""Run the frozen data-efficiency grid with a shared GPU lock and predictive WER scoring."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/followup_18781"
OUT = ROOT / "runs/data_efficiency_18781"
PILOT = ROOT / "runs/joint-pilot-18781-clean-other"
PY = ROOT / ".pilot-venv/bin/python"
ADAPTER = ROOT / ".adapter-venv/bin/python"
ENV = {"TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4", "HF_HUB_OFFLINE": "1"}
EVAL_ENV = {**ENV, "PYTHONPATH": str(ROOT / ".pilot-cache/fraction_eval_dependencies")}
FRACTIONS = (10, 30, 100)
METHODS = ("lora", "bottleneck", "prompt", "sft")
SETS = {"dev": ["l2_val_dual", "libri_dev_clean", "libri_dev_other"],
        "test": ["l2_test_dual", "libri_test_clean", "libri_test_other"]}
FROZEN_LO_RA = {"--lora_scope":"both", "--rank":"32", "--alpha":"64", "--lr":"2e-5",
                 "--lora_dropout":"0.05", "--epochs":"3", "--patience":"6", "--eval_every":"100"}


def read(path):
    return json.loads(path.read_text())


def save(path, item):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def event(kind, **kw):
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": kind, **kw}
    with (OUT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(record, flush=True)


def locked(name, command, environ=ENV):
    command = list(map(str, command))
    event("waiting_for_gpu", name=name)
    with open("/tmp/whisper_18781_gpu.lock","a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        event("start", name=name, command=command)
        start = time.monotonic()
        with (OUT / f"{name}.log").open("a", buffering=1) as output:
            output.write("\n" + shlex.join(command) + "\n")
            output.flush()
            proc = subprocess.run(command, cwd=ROOT, env={**os.environ, **environ}, stdout=output,
                                  stderr=subprocess.STDOUT)
        event("exit", name=name, exit=proc.returncode, wall_seconds=time.monotonic()-start)
        proc.check_returncode()


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def fit(method, pct):
    rows = DATA / f"train_{pct:03d}.jsonl"
    output = OUT / f"fit_{method}_{pct:03d}"
    if pct == 100 and method in ("lora", "bottleneck"):
        output = (PILOT / read(PILOT / "checkpoint.json")["attempt"] if method == "lora"
                  else ROOT / "runs/paired_A0")
        if not (output / "train_summary.json").exists():
            raise FileNotFoundError(f"Awaiting shared {method} fit in {output}")
    elif not (output / "train_summary.json").exists():
        if method in ("prompt", "sft"):
            entry = "train_soft_prompt.py" if method == "prompt" else "train_full.py"
            command = [PY, ROOT/"scripts"/entry]
            if (output/"last/current.json").exists():
                command.extend(["--resume-run", output])
            else:
                command.extend(["--out-dir",output,"--train-manifest",rows,"--model",ROOT/"models/whisper-small",
                                "--seed","18781","--epochs","3","--lr","1e-3" if method=="prompt" else "1e-5",
                                "--batch-size",4 if method=="prompt" else 1,
                                "--grad-accum",4 if method=="prompt" else 16,"--warmup-steps","50",
                                "--eval-batch-size","16"])
            command.extend(["--device","cuda","--save-every","100","--skip-final-evaluation"])
        elif method == "lora":
            template = read(PILOT/"pilot_config.json")["train_args"]
            command = [PY,"scripts/train_lora.py","--out_dir",output,"--model",ROOT/"models/whisper-small",
                       "--train_set",rows,*template]
        else:
            command = [ADAPTER,"scripts/train_adapter.py","--out_dir",output,"--model",ROOT/"models/whisper-small",
                       "--train_set",rows,"--placement","encoder","--bottleneck_dim","64","--lr","1e-4",
                       "--batch_size","16","--grad_accum","1","--epochs","3","--patience","0",
                       "--eval_every","200","--seed","18781","--num_workers","4","--eval_batch_size","32"]
        locked(f"fit_{method}_{pct:03d}", command)
    summary = read(output/"train_summary.json")
    consumed = summary.get("train_utts",summary.get("config",{}).get("training_utterances"))
    if consumed != read(DATA/"protocol.json")["manifests"][f"train_{pct:03d}"]["count"]:
        raise ValueError(f"Training input count mismatch {output}: {consumed}")
    return output


def evaluate(label, portion, method=None, fit_dir=None):
    dest = OUT / f"{portion}_{label}"
    frozen = {"device":"cuda","dtype":"float16","batch_size":32,"max_new_tokens":424,
              "num_beams":1,"max_samples":None}
    size = {"l2_val_dual":1007,"l2_test_dual":1011,"libri_dev_clean":2703,"libri_dev_other":2864,
            "libri_test_clean":2620,"libri_test_other":2939}
    if not (dest/"summary.json").exists() or read(dest/"summary.json")["status"] != "complete":
        cmd = [ADAPTER,"scripts/eval_whisper.py","--model",ROOT/"models/whisper-small","--offline",
               "--output-dir",dest,"--device","cuda","--dtype","float16","--batch-size","32",
               "--max-new-tokens","424","--datasets",*SETS[portion],"--run-name",label]
        if method:
            adapter_flag = {"prompt":"--soft-prompt","sft":"--full-checkpoint"}.get(method,"--adapter")
            cmd.extend([adapter_flag,fit_dir/"best","--baseline-summary",OUT/f"{portion}_base/summary.json"])
        if (dest/"run_config.json").exists():
            cmd.append("--resume")
        locked(f"{portion}_{label}",cmd,EVAL_ENV)
    summary = read(dest/"summary.json")
    if summary["status"]!="complete" or any(summary["protocol"][k]!=v for k,v in frozen.items()):
        raise ValueError(f"Summary failed protocol validation: {dest}")
    if list(summary["datasets"]) != SETS[portion] or any(v["utterances"]!=size[k] for k,v in summary["datasets"].items()):
        raise ValueError(f"Incomplete corpus decoding in {dest}")
    return summary


def freeze():
    inputs = read(DATA/"protocol.json")
    pilot = read(PILOT/"pilot_config.json")
    args = pilot["train_args"]
    if not all(args[args.index(k)+1]==v for k,v in FROZEN_LO_RA.items()):
        raise ValueError("Pilot LoRA configuration differs")
    code = ["run_data_efficiency.py","prepare_followup_manifests.py","train_full.py","train_soft_prompt.py",
            "train_adapter.py","train_lora.py","eval_whisper.py","soft_prompt.py","training_checkpoint.py"]
    spec = {"seed":18781,"target_fraction_counts":{p:inputs["manifests"][f"train_{p:03d}"]["count"] for p in FRACTIONS},
            "manifest_protocol_sha256":sha_file(DATA/"protocol.json"),"model_sha256":pilot["model_sha256"],
            "code_sha256":{n:sha_file(ROOT/"scripts"/n) for n in code},
            "methods":{"lora":{"train_args":args,"scale":1,"checkpoint":"lowest full validation WER"},
                       "bottleneck":{"placement":"encoder","width":64,"lr":1e-4,"warmup_ratio":.05,
                                     "epochs":3,"effective_batch":16,"validation_every_updates":200,"patience":0},
                       "prompt":{"prompt_tokens":20,"lr":.001,"epochs":3,"warmup_updates":50,
                                 "microbatch":4,"gradient_accumulation":4,"checkpoint":"lowest full L2 validation WER by epoch","dtype":"float32"},
                       "sft":{"lr":1e-5,"epochs":3,"warmup_updates":50,"microbatch":1,"gradient_accumulation":16,
                              "checkpoint":"lowest full L2 validation WER by epoch","dtype":"float32"}},
            "ranking":"At each fraction, rank methods by L2 validation WER among those with both source development WER increases at most 0.25 absolute points over the matched base. Ties: smaller worst degradation, then method name. Rank all four methods on L2 WER separately. Keep selected methods fixed for test; report all three test WERs for each. If none qualifies report that explicitly.",
            "evaluation":{"sets":SETS,"device":"cuda","dtype":"float16","batch":32,"max_new_tokens":424,"greedy_beams":1,
                          "torch":"2.8.0+cu129","transformers":"4.57.6","adapters":"1.3.0","peft":"0.22.0"},
            "exposure":"Three passes planned at every fraction. LoRA and SeqBn drop incomplete batches; SFT and prompt average loss by tokens across the last shorter batch. LoRA may stop early."}
    path = OUT/"frozen_protocol.json"
    if path.exists():
        if read(path)!=json.loads(json.dumps(spec)):
            raise ValueError(f"Frozen protocol changed; inspect {path}")
    else:
        save(path,spec)


def report():
    rows=[]
    selected={}
    for pct in FRACTIONS:
        group=[]
        for method in METHODS:
            label=f"{method}_{pct:03d}"
            row={"fraction_percent":pct,"method":method}
            for portion in SETS:
                path=OUT/f"{portion}_{label}/summary.json"
                if not path.exists() or read(path)["status"]!="complete":
                    continue
                s=read(path)
                base=read(OUT/f"{portion}_base/summary.json")
                ds=SETS[portion]
                wer={name:s["datasets"][name]["wer_percent"] for name in ds}
                delta={name:wer[name]-base["datasets"][name]["wer_percent"] for name in ds}
                row[portion]={"wer_percent":wer,"delta_pp":delta,"eligible":all(delta[x]<=.25+1e-9 for x in ds[1:]),
                              "decoding_seconds":sum(s["datasets"][n]["evaluation_seconds"] for n in ds),
                              "predictions_directory":str(path.parent.relative_to(ROOT))}
            if row.get("dev"):
                group.append(row)
                fitdir=fit(method,pct)
                summary=read(fitdir/"train_summary.json")
                row["fit"]={"path":str(fitdir.relative_to(ROOT)),"effective_batch":16,
                            "updates":summary.get("steps_run",summary.get("global_step")),
                            "trainable_parameters":summary.get("trainable_params",summary.get("trainable_parameters")),
                            "trainer_seconds":summary.get("train_time_sec",summary.get("training_seconds")),
                            "validation_seconds":summary.get("validation_seconds"),
                            "peak_allocation_gib":summary.get("peak_gpu_mem_gb",summary.get("peak_train_cuda_bytes",0)/1024**3),
                            "best_step":summary.get("best_step"),"best_epoch":summary.get("best_epoch")}
                rows.append(row)
        if len(group)==4:
            ds=SETS["dev"]
            def key(r):
                d=r["dev"]
                return (d["wer_percent"][ds[0]],max(d["delta_pp"][x] for x in ds[1:]),r["method"])
            ranked=sorted(group,key=key)
            eligible=[r for r in ranked if r["dev"]["eligible"]]
            selected[pct]={"all_methods_ranked_by_L2_dev":[r["method"] for r in ranked],
                           "budget_eligible_rank":[r["method"] for r in eligible],
                           "selected":eligible[0]["method"] if eligible else None}
    complete=len(rows)==12 and all("test" in r for r in rows)
    save(OUT/"data_efficiency_results.json",{"status":"complete" if complete else "in_progress",
         "development_selection":selected,"measurements":rows})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze()
        if args.prepare:
            return
        fits={}
        for pct in FRACTIONS:
            for method in METHODS:
                fits[method,pct]=fit(method,pct)
        for portion in SETS:
            evaluate("base",portion)
            for pct in FRACTIONS:
                for method in METHODS:
                    evaluate(f"{method}_{pct:03d}",portion,method,fits[method,pct])
                    report()
        report()
        event("complete")


if __name__=="__main__":
    main()

