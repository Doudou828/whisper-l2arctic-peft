"""Resolve deployed checkpoints and verify matched sequential and pooled decodes."""
import hashlib
import json
from pathlib import Path
import time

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
EVAL = "scripts/eval_whisper.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def rel(path):
    return path.relative_to(ROOT).as_posix()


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
