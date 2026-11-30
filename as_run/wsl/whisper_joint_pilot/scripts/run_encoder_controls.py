"""Fit encoder controls and compare against the locked joint and native-strength policies."""
from __future__ import annotations
import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
import subprocess
import numpy as np

from run_fixed_confirmation import ROOT, PILOT, MODEL, DATA, OUT as CONFIRMED, note
from scripts.run_joint_pilot import read_json, write_json, sha256, run_lock, require_model
from summarize_confirmation import dataset_statistics, records

OUT = ROOT / "runs/encoder-controls-18781"
BUNDLED_ARCHIVE = ROOT / "historical_inputs"
WORKSTATION_ARCHIVE = Path("/mnt/c/Users/Dongfeng Li/Documents/Codex/2026-11-24/new-chat/work/joint")
ARCHIVE = Path(os.environ.get("WHISPER_HISTORICAL_ROOT", BUNDLED_ARCHIVE if BUNDLED_ARCHIVE.is_dir() else WORKSTATION_ARCHIVE))
R6 = "lora_enc_r8_lr2e-5_sa"
MODELS = {"r6_refit": (8,16,["q_proj","k_proj","v_proj","out_proj","fc1","fc2"],1327104),
          "encoder_attention": (32,64,["q_proj","k_proj","v_proj","out_proj"],2359296)}
HISTORICAL_SPLITS = {"l2_val":"l2_val_dual","ls_dev":"libri_dev_clean","l2_test":"l2_test_dual","ls_test":"libri_test_clean"}

def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    pilot = read_json(PILOT / "pilot_config.json")
    cfg = ARCHIVE / "runs" / R6 / "config.json"
    hist = read_json(cfg)
    parameters = ("rank","alpha","target_modules","lora_scope","seed","lr","spec_augment","batch_size","grad_accum","eval_every","warmup_steps","epochs","patience","lora_dropout")
    expected = (8,16,MODELS["r6_refit"][2],"encoder",18781,2e-5,True,16,1,100,100,3,6,0.05)
    assert tuple(hist[k] for k in parameters) == expected
    configs = {}
    for name,(r,alpha,targets,_) in MODELS.items():
        args=list(pilot["train_args"])
        args[args.index("--rank")+1] = str(r)
        args[args.index("--alpha")+1] = str(alpha)
        args[args.index("--lora_scope")+1] = "encoder"
        args[args.index("--target_modules")+1:args.index("--rank")] = targets
        configs[name] = args
    assert sha256(ROOT/"scripts/train_lora.py") == pilot["script_sha256"]["train_lora.py"]
    assert sha256(ROOT/"scripts/eval_whisper.py") == pilot["script_sha256"]["eval_whisper.py"]
    manifest_hashes = {}
    for datasets in DATA.values():
        for name,(n,stem) in datasets.items():
            p=ROOT / "data" / f"manifest_{stem}.jsonl"
            assert len(records(p)) == n
            manifest_hashes[name] = sha256(p)
    freeze = {"training_seed":18781, "historical_R6_config": hist, "historical_R6_config_sha256":sha256(cfg),
        "train_args":configs, "expected_trainable_parameters":{k:v[3] for k,v in MODELS.items()},
        "pilot_config_sha256":sha256(PILOT/"pilot_config.json"), "model_sha256":pilot["model_sha256"],
        "manifest_sha256":manifest_hashes, "trainer_sha256":pilot["script_sha256"]["train_lora.py"],
        "eval_sha256":pilot["script_sha256"]["eval_whisper.py"],
        "comparison": "Fresh rank8 encoder attention+FFN recipe versus frozen pilot global and grouped; native rank32 encoder-only attention versus native rank32 joint attention. Position, and consequently trainable count, differ in the latter comparison.",
        "evaluation": "Full dev and test, native encoder strengths 1, identical matched base/float16 greedy settings to pilot. Checkpoint selection on L2 validation only."}
    dest = OUT / "frozen_protocol.json"
    if dest.is_file():
        if read_json(dest) != freeze: raise RuntimeError("Locked encoder control protocol changed")
    else:
        write_json(dest,freeze)
    return freeze

def archived_results():
    output = {"status":"archived predictions", "training":read_json(ARCHIVE/"runs"/R6/"train_summary.json"), "scores":{}, "source":"original L4 repository archive"}
    candidate=ARCHIVE/"results"/R6
    base=ARCHIVE/"results/baseline_whisper-small"
    for short,full in HISTORICAL_SPLITS.items():
        cp,bp=(p/f"{short}.hyp.jsonl" for p in (candidate,base))
        c,b=records(cp),records(bp)
        split = "dev" if full in DATA["dev"] else "test"
        stem = DATA[split][full][1]
        manifest = records(ROOT/"data"/f"manifest_{stem}.jsonl")
        assert c.keys()==b.keys()==manifest.keys()
        assert all(c[k]["ref"] == b[k]["ref"] == manifest[k]["text"] and c[k]["ref_norm"] == b[k]["ref_norm"] and c[k]["words"]==b[k]["words"] for k in c)
        n = sum(row["words"] for row in c.values())
        cw,bw=(100*sum(r["errors"] for r in t.values())/n for t in (c,b))
        assert math.isclose(cw,read_json(candidate/"summary.json")["results"][short]["wer"],abs_tol=1e-10)
        grouped = {}
        for identifier, row in c.items():
            key = identifier.split("_",1)[1] if full.startswith("l2_") else str(row["speaker_id"])
            cluster = grouped.setdefault(key, [0,0])
            cluster[0] += row["words"]
            cluster[1] += row["errors"] - b[identifier]["errors"]
        by_cluster = np.asarray([grouped[k] for k in sorted(grouped)])
        rng = np.random.default_rng(18781)
        sampled = by_cluster[rng.integers(len(by_cluster), size=(5000,len(by_cluster)))].sum(axis=1)
        ci = np.percentile(100*sampled[:,1]/sampled[:,0],(2.5,97.5)).tolist()
        output["scores"][full]={"recordings":len(c),"words":n,"r6_archived_wer":cw,"archived_base_wer":bw,"r6_minus_base_pp":cw-bw,"r6_minus_base_paired_ci95_pp":ci,
                                "prediction_sha256":sha256(cp),"base_prediction_sha256":sha256(bp)}
    output["unavailable"]=["libri_dev_other","libri_test_other"]
    return output

def checkpoint(name, spec):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    attempts=sorted(folder.glob("attempt-*"))
    if attempts and (attempts[-1]/"train_summary.json").exists():
        attempt=attempts[-1]
    else:
        attempt=folder/f"attempt-{len(attempts)+1:04d}"
        note(f"Fit {name}")
        subprocess.run([sys.executable,"scripts/train_lora.py","--out_dir",str(attempt),"--model",str(MODEL),*spec["train_args"][name]],cwd=ROOT,check=True)
    read = read_json(attempt/"train_summary.json")
    r,alpha,target_modules,count = MODELS[name]
    if (read["lora_scope"],read["rank"],read["alpha"],read["target_modules"],read["train_utts"],read["trainable_params"])!=("encoder",r,alpha,target_modules,9411,count):
        raise ValueError(f"Unexpected trained modules: {name}")
    ckpt=attempt/"best"
    file=ckpt/"adapter_model.safetensors"
    with file.open("rb") as h:
        length=struct.unpack("<Q",h.read(8))[0]
        tensors={k:v for k,v in json.loads(h.read(length)).items() if k!="__metadata__"}
    assert len(tensors)==12*len(target_modules)*2 and all(".encoder.layers." in k and ".decoder." not in k for k in tensors)
    assert sum(math.prod(v["shape"]) for v in tensors.values())==count
    write_json(folder/"checkpoint.json",{"attempt":attempt.name, "best_step":read["best_step"], "best_sha256":sha256(file),
               "last_sha256":sha256(attempt/"last/adapter_model.safetensors"),"lora_tensors":len(tensors),"trainable_parameters":count})
    return ckpt

def eval_model(split, name, ckpt, registry, spec):
    dest=OUT/name/split
    summary=dest/"summary.json"
    if not summary.is_file() or read_json(summary).get("status")!="complete":
        base=ROOT/registry[split]["base"]/"summary.json"
        cmd=[sys.executable,"scripts/eval_whisper.py","--model",str(MODEL),"--adapter",str(ckpt),"--datasets",*DATA[split],"--device","cuda","--dtype","float16",
             "--batch-size","32","--offline","--output-dir",str(dest),"--run-name",f"{name} seed 18781 {split}","--baseline-summary",str(base)]
        if (dest/"run_config.json").exists(): cmd.append("--resume")
        note(f"Evaluate encoder {name} on {split}")
        subprocess.run(cmd,cwd=ROOT,check=True)
    return dest

def verify(path,datasets,spec):
    summary=read_json(path/"summary.json")
    p=summary["protocol"]
    assert summary["status"]=="complete" and p["model_sha256"]==spec["model_sha256"]
    assert (p["device"],p["dtype"],p["batch_size"],p["max_new_tokens"],p["num_beams"],p["normalizer"],p["max_samples"])==("cuda","float16",32,440,1,"english",None)
    for name,(count,_) in datasets.items():
        assert summary["datasets"][name]["utterances"]==count
        assert p["manifests"][name]["sha256"]==spec["manifest_sha256"][name]
    return p

def write_control_csv(results):
    import csv
    path = OUT / "encoder_controls_scores.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "split", "dataset", "method", "wer_percent", "comparator", "wer_difference_pp", "paired_ci95_low_pp", "paired_ci95_high_pp"])
        for split, datasets in results["matched_fresh_scores"].items():
            for name, item in datasets.items():
                for method, wer in item["wer_percent"].items():
                    if method == "base":
                        writer.writerow(["fresh", split, name, method, wer, "", "", "", ""])
                        continue
                    for pair, stats in item["contrasts"].items():
                        model, comparator = pair.split("_minus_")
                        if model == method:
                            writer.writerow(["fresh", split, name, model, wer, comparator, stats["wer_difference_pp"], *stats["percentile_ci95_pp"]])
        for name, item in results["historical_R6"]["scores"].items():
            split = "dev" if name in DATA["dev"] else "test"
            writer.writerow(["archived", split, name, "R6", item["r6_archived_wer"], "archived_base", item["r6_minus_base_pp"], *item["r6_minus_base_paired_ci95_pp"]])
            writer.writerow(["archived", split, name, "archived_base", item["archived_base_wer"], "", "", "", ""])
    temp.replace(path)

def analyze(spec, registry):
    archive=read_json(OUT/"archived_r6_measurements.json")
    results={"status":"complete","training_seed":18781,"historical_R6":archive,"fresh_controls":{},"matched_fresh_scores":{},
             "intervals":"95% paired percentile bootstrap, 5000 draws, RNG seed 18781; L2 prompts and LS speakers. Conditional on these checkpoints and L2 speakers. Development also informed the selected joint gates.",
             "interpretation":{"practical":"Fresh rank8 encoder attention plus FFNs versus two frozen joint policies with the same base and matched decoding.",
                               "placement":"Native-strength rank32 attention-only encoder versus native-strength joint attention under the pilot training rule; scope changes trainable count and separately selected checkpoints."}}
    for name in MODELS:
        meta=read_json(OUT/name/"checkpoint.json")
        results["fresh_controls"][name]={**meta,"training_summary":read_json(OUT/name/meta["attempt"]/"train_summary.json")}
    for split,datasets in DATA.items():
        joint=PILOT/"gates-1_1_1" if split=="dev" else ROOT/"runs/proposal-sequence-18781/pooled-native-lora-test"
        paths={"base":ROOT/registry[split]["base"], **{k:ROOT/v for k,v in registry[split]["seeds"]["18781"].items()},
               "joint_native":joint, **{n:OUT/n/split for n in MODELS}}
        for name,path in paths.items():
            p=verify(path,datasets,spec)
            if name in MODELS: assert p["adapter_sha256"]["adapter_model.safetensors"]==results["fresh_controls"][name]["best_sha256"]
            if name=="joint_native":
                assert p["adapter_sha256"]["adapter_model.safetensors"]==read_json(PILOT/"checkpoint.json")["hashes"]["adapter_model.safetensors"]
                assert p.get("attention_scales",[1,1,1])==[1,1,1]
        contrasts=[(name,"base") for name in paths if name!="base"] + [("grouped","r6_refit"),("global","r6_refit"),("joint_native","encoder_attention")]
        results["matched_fresh_scores"][split] = {}
        for name,(_,stem) in datasets.items():
            results["matched_fresh_scores"][split][name]=dataset_statistics(name,ROOT/"data"/f"manifest_{stem}.jsonl",paths,contrasts)
    write_json(OUT/"encoder_controls_results.json",results)
    write_control_csv(results)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("phase",choices=["freeze","train-evaluate","analyze"])
    phase=ap.parse_args().phase
    spec=setup()
    if phase=="freeze":
        write_json(OUT/"archived_r6_measurements.json",archived_results())
        return
    registry=read_json(CONFIRMED/"evaluation_paths.json")
    if phase=="analyze":
        analyze(spec,registry)
        return
    assert require_model(MODEL)==spec["model_sha256"]
    with run_lock(OUT):
        for name in MODELS:
            ckpt=checkpoint(name,spec)
            for split,datasets in DATA.items():
                dest=eval_model(split,name,ckpt,registry,spec)
                p=verify(dest,datasets,spec)
                assert p["adapter_sha256"]["adapter_model.safetensors"]==sha256(ckpt/"adapter_model.safetensors")
    note("Fresh encoder controls completed")

if __name__=="__main__":
    main()
