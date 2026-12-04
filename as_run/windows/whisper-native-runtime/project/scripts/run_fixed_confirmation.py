"""Train fresh repeat seeds and evaluate development-locked policies on matched corpora."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_joint_pilot import read_json, require_model, run_lock, sha256, train, write_json

PILOT = ROOT / "runs/joint-pilot-18781-clean-other"
OUT = ROOT / "runs/joint-confirmation-18781-18783"
MODEL = ROOT / "models/whisper-small"
SEEDS = (18781, 18782, 18783)
POLICIES = {"global": [0.5, 0.5, 0.5], "grouped": [1, 0, 1]}
DATA = {
    "dev": {"l2_val_dual": (1007, "val_dual"), "libri_dev_clean": (2703, "librispeech_dev_clean"), "libri_dev_other": (2864, "librispeech_dev_other")},
    "test": {"l2_test_dual": (1011, "test_dual"), "libri_test_clean": (2620, "librispeech_test_clean"), "libri_test_other": (2939, "librispeech_test_other")},
}
DEV_OUTPUTS = {"base": "base", "global": "gates-0.5_0.5_0.5", "grouped": "gates-1_0_1"}

def note(message):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), message, flush=True)

def fit(seed, config):
    if seed == 18781:
        path = PILOT
    else:
        path = OUT / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    args = list(config["train_args"])
    args[args.index("--seed") + 1] = str(seed)
    fingerprint = {**config, "seed": seed, "train_args": args}
    if seed != 18781:
        target = path / "pilot_config.json"
        if target.exists() and read_json(target) != fingerprint:
            raise RuntimeError(f"Training configuration changed for {seed}")
        if not target.exists():
            write_json(target, fingerprint)
    with run_lock(path):
        note(f"Check or fit seed {seed}")
        ckpt = train(path, SimpleNamespace(model=MODEL), fingerprint)
        summary = read_json(ckpt.parent / "train_summary.json")
        note(f"Seed {seed} selected step {summary['best_step']} of {summary['steps_run']}")
        return ckpt

def evaluate(split, policy, seed, ckpt, base, config):
    datasets = DATA[split]
    inherited = split == "dev" and seed in (None, 18781)
    output = (PILOT / DEV_OUTPUTS[policy] if inherited else
              OUT / "evaluation" / split / (f"{seed}-{policy}" if seed else "base"))
    summary_path = output / "summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else {}
    if summary.get("status") != "complete":
        if inherited:
            raise RuntimeError(f"Incomplete pilot output: {output}")
        cmd = [sys.executable, "scripts/eval_whisper.py", "--model", str(MODEL), "--datasets", *datasets,
               "--output-dir", str(output), "--run-name", f"fixed {split} {seed or 'matched'} {policy}",
               "--device", "cuda", "--dtype", "float16", "--batch-size", "32", "--offline"]
        if policy != "base":
            cmd.extend(["--adapter", str(ckpt), "--attention-scales", *map(str,POLICIES[policy]), "--baseline-summary", str(base / "summary.json")])
            if split == "dev" and policy == "global":
                cmd.append("--verify-attention-gates")
        if (output / "run_config.json").exists():
            cmd.append("--resume")
        note(f"Evaluate {split} {seed} {policy}")
        subprocess.run(cmd, cwd=ROOT, check=True)
        summary = read_json(summary_path)
    p = summary["protocol"]
    if summary["status"] != "complete" or set(summary["datasets"]) != set(datasets) or p["model_sha256"] != config["model_sha256"]:
        raise ValueError(f"Invalid provenance for {output}")
    if (p["batch_size"], p["device"], p["dtype"], p["num_beams"], p["max_new_tokens"], p["normalizer"], p["max_samples"]) != (32,"cuda","float16",1,440,"english",None):
        raise ValueError(f"Changed decode settings: {output}")
    if policy == "base":
        if "adapter_path" in p: raise ValueError(f"Baseline unexpectedly adapted: {output}")
    else:
        if p["attention_scales"] != POLICIES[policy] or p["adapter_sha256"]["adapter_model.safetensors"] != sha256(ckpt / "adapter_model.safetensors"):
            raise ValueError(f"Changed adapter or policy: {output}")
    for dataset,(count,stem) in datasets.items():
        manifest = ROOT / "data" / f"manifest_{stem}.jsonl"
        if summary["datasets"][dataset]["utterances"] != count or p["manifests"][dataset]["sha256"] != sha256(manifest):
            raise ValueError(f"Changed manifest or incomplete evaluation: {output}/{dataset}")
    return output

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = read_json(PILOT / "pilot_config.json")
    result = read_json(PILOT / "pilot_results.json")
    assert all(POLICIES[k] == result["selection"]["0.25"][k]["scales"] for k in POLICIES)
    assert require_model(MODEL) == config["model_sha256"]
    assert all(sha256(ROOT / "scripts" / name) == h for name,h in config["script_sha256"].items())
    for key,stem in {"train":"train_dual","val":"val_dual","test":"test_dual","ls_dev":"librispeech_dev_clean","ls_other":"librispeech_dev_other"}.items():
        assert sha256(ROOT / "data" / f"manifest_{stem}.jsonl") == config["manifests"][key]["manifest_sha256"]
    freeze = {"seeds": list(SEEDS), "policy_scales": POLICIES, "order": ["encoder self", "decoder self", "decoder cross"],
              "source_budget_pp_each": 0.25, "source_result_sha256": sha256(PILOT / "pilot_results.json"),
              "pilot_config_sha256": sha256(PILOT / "pilot_config.json"), "checkpoint_selection": "Minimum same-seed L2 validation corpus WER at logged evaluations",
              "development_splits": list(DATA["dev"]), "test_splits": list(DATA["test"]), "base_revision": "973afd24965f72e36ca33b3055d56a652f456b4d"}
    lock = OUT / "frozen_protocol.json"
    if lock.exists():
        if read_json(lock) != freeze: raise RuntimeError("Frozen protocol changed.")
    else: write_json(lock, freeze)
    with run_lock(OUT):
        checkpoints = {seed: fit(seed, config) for seed in SEEDS}
        registry = {}
        for split in ("dev","test"):
            base = evaluate(split,"base",None,None,None,config)
            registry[split] = {"base": str(base.relative_to(ROOT)), "seeds": {}}
            for seed in SEEDS:
                policies = {name:str(evaluate(split,name,seed,checkpoints[seed],base,config).relative_to(ROOT)) for name in POLICIES}
                registry[split]["seeds"][str(seed)] = policies
        write_json(OUT / "evaluation_paths.json", registry)
        note("All seeds, splits, and locked policies complete")

if __name__ == "__main__":
    os.chdir(ROOT)
    main() 
