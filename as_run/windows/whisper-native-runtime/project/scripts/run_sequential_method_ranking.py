"""Decode each sequential deployment with the exact 424-token pooled evaluation protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

if os.name == "posix":
    import fcntl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sequential-method-ranking-18781"
POOLED = ROOT / "runs/data_efficiency_18781"
LORA = ROOT / "runs/proposal-sequence-18781/lora"
TRAIN = {"adapter": ROOT / "runs/sequential_encoder_adapter_18781",
         "sft": ROOT / "runs/sequential_sft_prompt_18781/sft",
         "prompt": ROOT / "runs/sequential_sft_prompt_18781/prompt"}
METHODS = ("lora", "sft", "adapter", "prompt")
SPLITS = {"dev": ["l2_val_dual", "libri_dev_clean", "libri_dev_other"],
          "test": ["l2_test_dual", "libri_test_clean", "libri_test_other"]}
FLAGS = {"full": "--full-checkpoint", "adapter": "--adapter", "prompt": "--soft-prompt"}
FINGERPRINT = {"full": "full_checkpoint_sha256", "adapter": "adapter_sha256",
               "prompt": "soft_prompt_sha256"}
GPU_LOCK = Path("/tmp/whisper_18781_gpu.lock")
PYTHON = ROOT / ".adapter-venv/bin/python"
ENV = dict(os.environ, PYTHONPATH=str(ROOT/".pilot-cache/fraction_eval_dependencies"),
           HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4")
EVAL = "scripts/eval_whisper.py"

# A bounded allocator allows the same FP16, batch-32 computation while another
# job holds memory. This wrapper does not change the model, decoder or batch.
CAPPED_EVAL = """
import runpy
import sys
from pathlib import Path
import torch
cap_mib = int(sys.argv[1])
torch.cuda.set_per_process_memory_fraction(cap_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
sys.argv = sys.argv[2:]
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
runpy.run_path(sys.argv[0], run_name="__main__")
"""



def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def rel(path):
    return str(path.relative_to(ROOT))


def status(message):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def deployed(method, stage):
    if method == "lora":
        folder = LORA / f"stage{stage}"
        if not (folder/"train_summary.json").exists():
            return None
        return {"method": method, "stage": stage, "kind": "full", "checkpoint": rel(folder/"merged"),
                "best_step": read(folder/"train_summary.json")["best_step"]}
    file = TRAIN[method]/f"stage{stage}"/"deployment.json"
    if not file.exists():
        return None
    entry = read(file)
    if entry["method"] != method or entry["stage"] != stage or entry["kind"] not in {*FLAGS, "base"}:
        raise ValueError(f"Unexpected deployment at {file}")
    return entry


def verify(folder, portion, baseline, kind=None, checkpoint=None):
    data = read(folder/"summary.json")
    if data["status"] != "complete" or set(data["datasets"]) != set(SPLITS[portion]):
        raise ValueError(f"Incomplete evaluation: {folder}")
    p, b = data["protocol"], baseline["protocol"]
    equal = ["model_sha256", "normalizer", "num_beams", "max_new_tokens", "max_samples",
             "batch_size", "device", "dtype", "decode_policy", "seed", "manifests"]
    if any(p[k] != b[k] for k in equal) or any(
        data["environment"].get(k) != baseline["environment"].get(k) for k in ["transformers", "torch", "jiwer"]):
        raise ValueError(f"Evaluation protocol mismatch: {folder}")
    if [p[k] for k in ("max_new_tokens", "batch_size", "dtype", "num_beams", "max_samples")] != [424,32,"float16",1,None]:
        raise ValueError("Expected full-split greedy 424-token evaluation")
    if kind and kind != "base":
        checks = p[FINGERPRINT[kind]]
        # Resolved eval checkpoint contains the tensors and config actually decoded.
        key = {"full":"full_checkpoint_path","adapter":"adapter_path","prompt":"soft_prompt_path"}[kind]
        resolved = Path(p[key])
        if not resolved.is_absolute():
            resolved = ROOT / resolved
        designated = checkpoint.resolve()
        if (designated/"current.json").exists():
            designated = (designated / read(designated/"current.json")["snapshot"]).resolve()
        if resolved.resolve() != designated:
            raise ValueError(f"Evaluation used a different checkpoint: {resolved} != {designated}")
        for file, expected in checks.items():
            if digest(designated/file) != expected:
                raise ValueError(f"Changed checkpoint: {designated/file}")


def decode(folder, portion, spec):
    checkpoint = ROOT / spec["checkpoint"]
    baseline = POOLED/f"{portion}_base"
    command = [str(PYTHON), EVAL, "--model", str(ROOT/"models/whisper-small"), "--offline",
               "--device", "cuda", "--dtype", "float16", "--batch-size", "32",
               "--max-new-tokens", "424", "--datasets", *SPLITS[portion], "--output-dir", str(folder),
               FLAGS[spec["kind"]], str(checkpoint), "--baseline-summary", str(baseline/"summary.json")]
    if (folder/"run_config.json").is_file():
        command.append("--resume")
    log = OUT/(folder.name+".log")
    minimum_free = 3075
    while True:
        with GPU_LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                query = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                                text=True, timeout=8, stderr=subprocess.DEVNULL)
                free = int(query.splitlines()[0].strip())
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError, IndexError):
                free = 0
            if free >= minimum_free:
                env = ENV
                call = command
                if free < 4800:
                    cap_mib = min(free-630, 3100)
                    env = dict(ENV, PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.68,expandable_segments:True")
                    call = [command[0], "-c", CAPPED_EVAL, str(cap_mib), *command[1:]]
                    status(f"Decoding {folder.name} with a {cap_mib} MiB allocator cap")
                else:
                    status(f"Decoding {folder.name}")
                with log.open("a") as out:
                    result = subprocess.run(call, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
                if result.returncode:
                    message = log.read_text(errors="replace")[-5000:]
                    if not any(term in message.lower() for term in ("out of memory", "cuda error: unknown error", "cuda driver error", "cuda initialization")):
                        raise RuntimeError(f"Decode failed, see {log}: {message[-600:]}")
                    minimum_free = min(4800, max(minimum_free, free+300))
                    if "--resume" not in command and (folder/"run_config.json").is_file():
                        command.append("--resume")
                    status(f"Waiting to retry {folder.name} after GPU memory contention")
                else:
                    break
        time.sleep(25)


def main(wait):
    OUT.mkdir(exist_ok=True, parents=True)
    lock = (OUT/".controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    pooled_names = {"lora":"lora","sft":"sft","adapter":"bottleneck","prompt":"prompt"}
    paths = {"base":{}, "pooled":{m:{} for m in METHODS},
             "sequential":{m:{str(i):{} for i in (1,2,3)} for m in METHODS}}
    frozen = {"question":"Does the Full FT / LoRA / encoder bottleneck / soft prompt ranking change from pooled to sequential accent adaptation?",
              "primary":"Compare 100% pooled versus stage 3 all-speaker L2 corpus WER on matched held-out recordings; rank ascending.",
              "secondary":"Rank on development, apply +0.25 pp separately to each clean and other source split, and evaluate all accent pairs at each stage.",
              "uncertainty":"Pair utterances by ID, cluster-bootstrap by L2 prompt. Sample uncertainty is conditional on the observed speakers, training seed and stage order. Six pairwise comparisons are descriptive.",
              "stage_groups":[["Arabic","Hindi"],["Korean","Mandarin"],["Spanish","Vietnamese"]],
              "method_scope":"Target-only adaptation. Use native full-strength joint LoRA, width-64 encoder SeqBn, 20 decoder virtual tokens and full-model tuning.",
              "selection":"Incoming and each of three epoch ends are candidates at every sequential stage. Earliest lowest current-group development WER wins. Pre-existing pooled fits use their published checkpoint schedules.",
              "pooled_results_sha256":digest(POOLED/"data_efficiency_results.json"),
              "splits_sha256":digest(ROOT/"data/followup_18781/protocol.json"),
              "evaluator_sha256":digest(ROOT/EVAL),"inference":{"token_cap":424,"dtype":"float16","batch":32,"beams":1},
              "selection_context":"Pooled and LoRA-sequence outcomes were already known. Remaining arms are evaluated after freezing this protocol. Test decoding begins after all stage selections are committed."}
    if (OUT/"frozen_protocol.json").exists() and read(OUT/"frozen_protocol.json") != frozen:
        raise ValueError("Changed comparison protocol")
    save(OUT/"frozen_protocol.json", frozen)
    baselines = {}
    for portion in SPLITS:
        base = POOLED/f"{portion}_base"
        baselines[portion] = read(base/"summary.json")
        verify(base, portion, baselines[portion])
        paths["base"][portion] = rel(base)
        for method, label in pooled_names.items():
            d = POOLED/f"{portion}_{label}_100"
            verify(d, portion, baselines[portion])
            paths["pooled"][method][portion] = rel(d)
    validated = {}
    while True:
        available = {(m,s):deployed(m,s) for m in METHODS for s in (1,2,3)}
        all_fixed = all(available.values())
        progress = False
        for portion in SPLITS:
            if portion=="test" and not all_fixed:
                continue
            for (m,s), spec in available.items():
                trail = paths["sequential"][m][str(s)]
                if not spec or portion in trail:
                    continue
                if spec["kind"] == "base":
                    trail[portion] = paths["base"][portion]
                else:
                    checkpoint = (ROOT/spec["checkpoint"]).resolve()
                    key = (spec["kind"], str(checkpoint), portion)
                    if key in validated:
                        folder = validated[key]
                    else:
                        folder = OUT/f"{m}_stage{s}_{portion}"
                        summary = folder/"summary.json"
                        if not summary.is_file() or read(summary)["status"] != "complete":
                            decode(folder, portion, spec)
                        verify(folder,portion,baselines[portion],spec["kind"],checkpoint)
                        validated[key] = folder
                    trail[portion] = rel(folder)
                progress = True
                status(f"Verified {m} stage {s} {portion}")
                save(OUT/"evaluation_paths.json",paths)
        if all_fixed and all(len(row)==2 for stages in paths["sequential"].values() for row in stages.values()):
            save(OUT/"deployments.json",{m:{str(s):available[m,s] for s in (1,2,3)} for m in METHODS})
            status("All deployment evaluations complete")
            return
        if not wait:
            return
        if not progress:
            time.sleep(30)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait-for-fits",action="store_true")
    main(p.parse_args().wait_for_fits)
