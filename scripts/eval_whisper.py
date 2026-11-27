#!/usr/bin/env python3
"""Resumable Whisper evaluation on CUDA/MPS/CPU with PEFT adapters or shallow soft prompts."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATASETS = {
    "l2_test_dual": ("target", "manifest_test_dual.jsonl"),
    "l2_test_seen_prompts": ("target", "manifest_test_seen_prompts.jsonl"),
    "l2_test_speaker_only": ("target", "manifest_test.jsonl"),
    "l2_val_dual": ("target", "manifest_val_dual.jsonl"),
    "libri_test_clean": ("source", "manifest_librispeech_test_clean.jsonl"),
    "libri_dev_clean": ("source", "manifest_librispeech_dev_clean.jsonl"),
    "libri_dev_other": ("source", "manifest_librispeech_dev_other.jsonl"),
    "libri_test_other": ("source", "manifest_librispeech_test_other.jsonl"),
}
COUNT_KEYS = ("hits", "substitutions", "deletions", "insertions")
DATASET_ALIASES = {
    "l2_test": "l2_test_dual", "l2_val": "l2_val_dual",
    "ls_test": "libri_test_clean", "ls_dev": "libri_dev_clean",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matches_training_base(saved_hashes, current_hashes, model_path):
    if saved_hashes == current_hashes:
        return True
    # Historical prompt/SFT trainers fingerprinted top-level JSON, safetensors
    # and BPE merges. Reproduce that full schema only for a safetensors base.
    if not any(name.endswith(".safetensors") for name in current_hashes):
        return False
    old_files = {*model_path.glob("*.json"), *model_path.glob("*.safetensors"), *model_path.glob("merges.txt")}
    if not isinstance(saved_hashes, dict) or set(saved_hashes) != {p.name for p in old_files}:
        return False
    return all(saved_hashes[p.name] == (current_hashes.get(p.name) or sha256(p)) for p in old_files)


def adapter_metadata(path, attention_scales=None):
    from scripts.adapter_model import is_adapterhub_checkpoint

    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise SystemExit(f"Missing adapter configuration: {config_path}")
    adapterhub = is_adapterhub_checkpoint(path)
    config = json.loads(config_path.read_text())
    if config.get("peft_type") in {"PREFIX_TUNING", "PROMPT_TUNING", "P_TUNING", "MULTITASK_PROMPT_TUNING"}:
        raise SystemExit("Prompt/prefix checkpoints need dedicated generation support")
    if attention_scales is not None and (adapterhub or config.get("peft_type") != "LORA"):
        raise SystemExit("--attention-scales requires a joint attention-only PEFT LoRA checkpoint")
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in {".json", ".safetensors", ".bin"})
    weight_files = [p for p in files if p.suffix in {".bin", ".safetensors"}]
    if adapterhub:
        weight_files = [p for p in weight_files if p.name in
                        {"pytorch_adapter.bin", "pytorch_adapter.safetensors", "adapter.safetensors"}]
    if not weight_files:
        raise SystemExit(f"Adapter weights are missing: {path}. Restore the complete checkpoint.")
    protocol = {"adapter_path": str(path), "adapter_sha256": {p.name: sha256(p) for p in files}}
    if adapterhub:
        protocol["adapter_backend"] = "adapterhub"
    if attention_scales is not None:
        from scripts.attention_gates import GROUPS
        protocol.update(attention_scales=attention_scales, attention_scale_order=list(GROUPS))
    return protocol


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_manifest(path, root=ROOT, limit=None):
    rows, ids = [], set()
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        for field in ("id", "audio", "text"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path}:{line_number}: missing/empty {field}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate sample ID: {row['id']}")
        ids.add(row["id"])
        if not (root / row["audio"]).is_file():
            raise FileNotFoundError(root / row["audio"])
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows[:limit] if limit is not None else rows


def load_audio(path, target_sr=16000):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"Empty or non-finite audio: {path}")
    duration = len(audio) / sr
    if sr != target_sr:
        divisor = math.gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // divisor, sr // divisor)
    return np.asarray(audio, dtype=np.float32), duration


def error_counts(reference, hypothesis):
    import jiwer

    result = jiwer.process_words(reference, hypothesis)
    return {key: int(getattr(result, key)) for key in COUNT_KEYS}


def aggregate(records):
    counts = {key: sum(row[key] for row in records) for key in COUNT_KEYS}
    words = counts["hits"] + counts["substitutions"] + counts["deletions"]
    errors = counts["substitutions"] + counts["deletions"] + counts["insertions"]
    return {
        "utterances": len(records),
        "audio_hours": sum(row["duration_seconds"] for row in records) / 3600,
        "reference_words": words,
        **counts,
        "wer_percent": 100 * errors / words if words else None,
        "generation_limit_warnings": sum(row["generation_limit_reached"] for row in records),
    }


def summarize(records):
    from scripts.asr_common import corpus_wer

    result = aggregate(records)
    stats = [
        {"words": row["hits"] + row["substitutions"] + row["deletions"],
         "sub": row["substitutions"], "del": row["deletions"], "ins": row["insertions"],
         "errors": row["substitutions"] + row["deletions"] + row["insertions"]}
        for row in records
    ]
    result["wer_ci95"] = corpus_wer(stats, n_boot=1000, seed=18781).get("ci95")
    for field in ("accent", "speaker_id"):
        groups = defaultdict(list)
        for row in records:
            if row.get(field) is not None:
                groups[str(row[field])].append(row)
        result["by_" + field] = {key: aggregate(group) for key, group in sorted(groups.items())}
    result["evaluation_seconds"] = sum(row["evaluation_seconds"] for row in records)
    duration = sum(row["duration_seconds"] for row in records)
    result["real_time_factor"] = result["evaluation_seconds"] / duration if duration else None
    return result


def synchronize(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def transcribe_batch(model, processor, audios, torch, device, dtype, beams, max_tokens):
    # Long-form Whisper requires timestamps and must not truncate to 30 seconds.
    long_form = any(len(audio) > 30 * 16000 for audio in audios)
    if long_form and len(audios) != 1:
        raise ValueError("Long audio must be decoded individually")
    features = processor.feature_extractor(
        audios,
        sampling_rate=16000,
        return_tensors="pt",
        return_attention_mask=True,
        padding="longest" if long_form else "max_length",
        truncation=not long_form,
    )
    generation = {
        "language": "en", "task": "transcribe", "do_sample": False,
        "num_beams": beams, "max_new_tokens": max_tokens,
        "return_timestamps": long_form, "condition_on_prev_tokens": False,
        "use_cache": True,
    }
    with torch.inference_mode():
        tokens = model.generate(
            input_features=features.input_features.to(device=device, dtype=dtype),
            attention_mask=features.attention_mask.to(device=device),
            **generation,
        )
    token_lists = tokens.cpu().tolist()
    texts = processor.batch_decode(token_lists, skip_special_tokens=True)
    # Native Whisper generation (Transformers 4.57) removes decoder-input
    # tokens and EOS. Padding for shorter batch members still uses EOS.
    warnings = [
        not long_form and len(ids) >= max_tokens
        and processor.tokenizer.eos_token_id not in ids
        for ids in token_lists
    ]
    return texts, warnings


def read_predictions(path, rows):
    """Recover a partial final line after interruption; validate every cached input."""
    if not path.exists():
        return []
    expected = {row["id"]: row for row in rows}
    records, seen, valid_bytes = [], set(), 0
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw)
            source = expected.get(row["id"])
            if source is None or row["id"] in seen:
                raise ValueError(f"Unexpected/duplicate cached ID in {path}: {row['id']}")
            if row["audio"] != source["audio"] or row["reference"] != source["text"]:
                raise ValueError(f"Cached input changed: {row['id']}")
            seen.add(row["id"])
            records.append(row)
            valid_bytes += len(raw)
    with path.open("r+b") as handle:
        handle.truncate(valid_bytes)
    return records


def evaluate_dataset(name, rows, out, model, processor, normalizer, torch, args, dtype):
    from tqdm import tqdm

    prediction_path = out / f"{name}.predictions.jsonl"
    records = read_predictions(prediction_path, rows) if args.resume else []
    completed = {row["id"] for row in records}
    pending = [row for row in rows if row["id"] not in completed]
    progress = tqdm(total=len(rows), initial=len(records), desc=name, mininterval=5)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    observed_mps_bytes = 0

    with prediction_path.open("a", encoding="utf-8") as handle:
        index = 0
        while index < len(pending):
            synchronize(torch, args.device)
            started = time.perf_counter()
            batch, audios, durations = [], [], []
            while index < len(pending) and len(batch) < args.batch_size:
                row = pending[index]
                audio, duration = load_audio(ROOT / row["audio"])
                if len(audio) > 480000 and batch:
                    break
                batch.append(row)
                audios.append(audio)
                durations.append(duration)
                index += 1
                if len(audio) > 480000:
                    break
            hypotheses, warnings = transcribe_batch(
                model, processor, audios, torch, args.device, dtype,
                args.num_beams, args.max_new_tokens,
            )
            synchronize(torch, args.device)
            elapsed = time.perf_counter() - started
            if args.device == "mps":
                observed_mps_bytes = max(observed_mps_bytes, torch.mps.current_allocated_memory())
            for row, hypothesis, duration, warning in zip(batch, hypotheses, durations, warnings):
                reference_norm = normalizer(row["text"]).strip()
                hypothesis_norm = normalizer(hypothesis).strip()
                record = {
                    "id": row["id"], "audio": row["audio"],
                    "speaker_id": row.get("speaker_id"), "accent": row.get("accent"),
                    "reference": row["text"], "hypothesis": hypothesis.strip(),
                    "reference_normalized": reference_norm,
                    "hypothesis_normalized": hypothesis_norm,
                    "duration_seconds": duration,
                    **error_counts(reference_norm, hypothesis_norm),
                    "generation_limit_reached": warning,
                    "evaluation_seconds": elapsed / len(batch),
                }
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            progress.update(len(batch))
    progress.close()
    if len(records) != len(rows):
        raise RuntimeError(f"Incomplete evaluation: {name}")
    result = summarize(records)
    result["domain"] = DATASETS[name][0]
    result["predictions_file"] = prediction_path.name
    result["cuda_peak_allocated_bytes_this_session"] = (
        torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    )
    result["mps_max_observed_allocated_bytes_this_session"] = observed_mps_bytes or None
    write_json(out / f"{name}.metrics.json", result)
    print(f"{name}: WER={result['wer_percent']:.3f}% ({result['utterances']} utterances)", flush=True)
    return result


def compare_baseline(summary, baseline_path):
    baseline = json.loads(Path(baseline_path).read_text())
    if "protocol" not in baseline or "datasets" not in baseline:
        raise ValueError("Legacy summary schema: use a baseline evaluated with this unified evaluator for automatic comparisons")
    fields = ["normalizer", "num_beams", "max_new_tokens", "max_samples", "decode_policy"]
    if "attention_scales" in summary["protocol"]:
        if any(key in baseline["protocol"] for key in ("adapter_path", "soft_prompt_path", "full_checkpoint_path")):
            raise ValueError("The gate sweep needs an unadapted baseline evaluated on the same manifests")
        fields.extend(("model_sha256", "device", "dtype", "batch_size"))
    for field in fields:
        if summary["protocol"][field] != baseline["protocol"][field]:
            raise ValueError(f"Baseline protocol mismatch: {field}")
    comparisons = {}
    for name, result in summary["datasets"].items():
        if name not in baseline["datasets"]:
            raise ValueError(f"Baseline lacks {name}")
        if summary["protocol"]["manifests"][name] != baseline["protocol"]["manifests"][name]:
            raise ValueError(f"Baseline manifest mismatch: {name}")
        base_wer = baseline["datasets"][name]["wer_percent"]
        current_wer = result["wer_percent"]
        field = "target_gain_pp" if result["domain"] == "target" else "source_forgetting_pp"
        comparisons[name] = {
            "baseline_wer_percent": base_wer, "current_wer_percent": current_wer,
            field: base_wer - current_wer if result["domain"] == "target" else current_wer - base_wer,
        }
    return comparisons


def write_markdown(path, summary):
    protocol = summary["protocol"]
    lines = [
        f"# {summary['run_name']} results", "",
        f"- Status: {summary['status']}",
        f"- Started at (UTC): {summary['started_at_utc']}",
        f"- Model: `{protocol['model_path']}`",
        f"- Device: {summary['environment']['device']}; {summary['environment']['machine']}",
        f"- Precision: {protocol['dtype']}; batch size: {protocol['batch_size']}",
        f"- Text normalization: {protocol['normalizer']}, applied to both references and hypotheses.",
        f"- Decoding: English transcription; no sampling; beams={protocol['num_beams']}; max_new_tokens={protocol['max_new_tokens']}.",
        "- Audio: mono, resampled to 16 kHz; recordings longer than 30 seconds are decoded individually in full using native timestamp-based long-form decoding. Special tokens are removed from the decoded text.",
        "- No reference transcripts, ARCTIC PROMPTS, or text from other recordings are supplied as decoding prompts.",
        "- WER = 100 × (substitutions + deletions + insertions) / reference words; counts are pooled across the corpus, rather than averaging utterance WERs.",
        f"- Sample scope: {'complete manifests' if protocol['max_samples'] is None else 'first '+str(protocol['max_samples'])+' utterances per dataset; smoke test only'}.",
        "", "| Dataset | Domain | Utterances | Audio hours | Reference words | S | D | I | WER (%) | Evaluation minutes | RTF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if "soft_prompt_path" in protocol:
        lines[5:5] = [
            f"- Adaptation: shallow decoder-input soft prompt; {protocol['num_virtual_tokens']} learned vectors after SOT, before the language/task controls; frozen backbone.",
            f"- Soft prompt checkpoint: `{protocol['soft_prompt_path']}` (hashes recorded in summary.json).",
        ]
    if "full_checkpoint_path" in protocol:
        lines[5:5] = [
            "- Adaptation: full-parameter supervised fine-tuning; encoder and decoder updated.",
            f"- Full checkpoint: `{protocol['full_checkpoint_path']}` (hashes recorded in summary.json).",
        ]
    for name, metrics in summary["datasets"].items():
        lines.append(
            f"| {name} | {metrics['domain']} | {metrics['utterances']} | {metrics['audio_hours']:.3f} "
            f"| {metrics['reference_words']} | {metrics['substitutions']} | {metrics['deletions']} "
            f"| {metrics['insertions']} | {metrics['wer_percent']:.3f} "
            f"| {metrics['evaluation_seconds']/60:.2f} | {metrics['real_time_factor']:.3f} |"
        )
    lines += ["", "Evaluation time includes audio loading, resampling, feature extraction, and generation; model loading is excluded. RTF = evaluation seconds / audio seconds.", ""]
    for name, metrics in summary["datasets"].items():
        if metrics["by_accent"]:
            lines += [f"## {name}: results by accent", "", "| Accent | Utterances | Reference words | WER (%) |", "|---|---:|---:|---:|"]
            for accent, group in metrics["by_accent"].items():
                lines.append(f"| {accent} | {group['utterances']} | {group['reference_words']} | {group['wer_percent']:.3f} |")
            lines.append("")
    if summary.get("comparison"):
        lines += ["## Comparison with the original model", "", "```json", json.dumps(summary["comparison"], indent=2, ensure_ascii=False), "```", ""]
    else:
        lines += ["No baseline comparison was supplied. For an unadapted baseline, target gain and source forgetting can only be calculated after evaluating an adapted model under the same protocol.", ""]
    lines += [
        "## Reproducibility and provenance", "",
        "- `summary.json`: full configuration, model and manifest SHA-256 hashes, dependency versions, metrics, and runtime.",
        "- `*.predictions.jsonl`: per-utterance raw and normalized transcripts with S/D/I error counts.",
        "- `*.metrics.json`: overall WER and breakdowns by speaker and accent.",
        "- Use validation sets for data and hyperparameter decisions; keep the evaluation protocol consistent between baseline and adapted models.",
        "- Memory figures, if recorded, describe inference allocations only. MPS values are sampled after batches and are not peak training memory.",
    ]
    for name, metrics in summary["datasets"].items():
        if metrics["generation_limit_warnings"]:
            lines.append(f"- Warning: {metrics['generation_limit_warnings']} utterances in {name} reached the short-form generation limit; inspect these before reporting final results.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    local_model = ROOT / "models/whisper-small"
    parser.add_argument("--model", default=str(local_model) if local_model.is_dir() else "openai/whisper-small",
                        help="Local complete Whisper checkpoint or Hugging Face model ID")
    adaptation = parser.add_mutually_exclusive_group()
    adaptation.add_argument("--adapter", type=Path, help="Local PEFT or AdapterHub bottleneck checkpoint")
    parser.add_argument("--attention-scales", nargs=3, type=float, metavar=("ENC_SELF", "DEC_SELF", "DEC_CROSS"),
                        help="Scale a joint attention-only LoRA checkpoint before merging")
    parser.add_argument("--verify-attention-gates", action="store_true",
                        help="Check logits on up to three fixed L2 validation recordings before merging")
    adaptation.add_argument("--soft-prompt", type=Path, help="Local shallow decoder-input soft prompt checkpoint")
    adaptation.add_argument("--full-checkpoint", type=Path, help="Full SFT checkpoint; --model remains the original base for tokenizer/provenance")
    parser.add_argument("--offline", action="store_true", help="Do not download a Hugging Face model; use local files/cache only")
    parser.add_argument("--datasets", "--sets", nargs="+", choices=DATASETS,
                        type=lambda name: DATASET_ALIASES.get(name, name),
                        default=["l2_test_dual", "libri_test_clean"])
    parser.add_argument("--output-dir", "--out_dir", type=Path, default=ROOT / "results/baseline_unified")
    parser.add_argument("--run-name", default="Whisper-small baseline")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=4)
    parser.add_argument("--num-beams", "--num_beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=440)
    parser.add_argument("--normalizer", choices=["english", "basic"], default="english")
    parser.add_argument("--max-samples", "--max_samples", type=int, help="First N records per dataset, ONLY for smoke tests")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--baseline-summary", type=Path, help="Compute target gain/source forgetting in percentage points")
    args = parser.parse_args()
    for name in ("batch_size", "num_beams", "max_new_tokens", "max_samples"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.max_new_tokens > 444:
        parser.error("Whisper-small has 448 decoder positions; use max_new_tokens <= 444")
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("Duplicate dataset names")
    if args.attention_scales is not None and (not args.adapter or not all(map(math.isfinite, args.attention_scales))):
        parser.error("--attention-scales requires --adapter and three finite scales")
    if args.verify_attention_gates and (args.attention_scales is None or "l2_val_dual" not in args.datasets):
        parser.error("--verify-attention-gates requires --attention-scales and --datasets including l2_val_dual")
    return args


def main():
    args = parse_args()
    try:
        import torch
        import transformers
        import jiwer
        import scipy
        import soundfile
        import numpy
        from importlib.metadata import version
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer
    except ImportError as error:
        raise SystemExit(f"Missing dependency: {error}. Install requirements-eval.txt in a virtual environment.")

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but unavailable")
    if args.dtype == "auto":
        args.dtype = "float16" if args.device == "cuda" else "float32"
    if args.device == "cpu" and args.dtype == "float16":
        raise SystemExit("Use float32 on CPU")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(18781)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    from scripts.model_snapshot import model_files, resolve_model
    args.model = resolve_model(str(args.model), offline=args.offline)
    manifests = {name: ROOT / "data" / DATASETS[name][1] for name in args.datasets}
    rows = {name: load_manifest(path, limit=args.max_samples) for name, path in manifests.items()}
    base_files = model_files(args.model)
    base_uses_safetensors = any(path.suffix == ".safetensors" for path in base_files)
    base_hashes = {p.relative_to(args.model).as_posix(): sha256(p) for p in base_files}
    adapter_protocol = {}
    if args.adapter:
        args.adapter = args.adapter.resolve()
        adapter_protocol = adapter_metadata(args.adapter, args.attention_scales)
    adapterhub = adapter_protocol.get("adapter_backend") == "adapterhub"
    if args.soft_prompt:
        args.soft_prompt = args.soft_prompt.resolve()
        from scripts.training_checkpoint import resolve_checkpoint
        args.soft_prompt = resolve_checkpoint(args.soft_prompt, training=False)
        prompt_config_path = args.soft_prompt / "soft_prompt_config.json"
        prompt_weights_path = args.soft_prompt / "soft_prompt.safetensors"
        prompt_config = json.loads(prompt_config_path.read_text())
        if not matches_training_base(prompt_config.get("base_model_sha256"), base_hashes, args.model):
            raise SystemExit("Soft prompt was trained with different base-model files")
        if args.max_new_tokens + prompt_config["num_virtual_tokens"] + 4 > 448:
            raise SystemExit("Soft prompt plus generation exceeds the decoder context; reduce --max-new-tokens for both baseline and adapted evaluation")
        adapter_protocol = {
            "soft_prompt_path": str(args.soft_prompt),
            "soft_prompt_sha256": {p.name: sha256(p) for p in [prompt_config_path, prompt_weights_path]},
            "num_virtual_tokens": prompt_config["num_virtual_tokens"],
        }
    if args.full_checkpoint:
        from scripts.training_checkpoint import resolve_checkpoint
        args.full_checkpoint = resolve_checkpoint(args.full_checkpoint.resolve(), training=False)
        full_config = json.loads((args.full_checkpoint / "full_tuning_config.json").read_text())
        if not matches_training_base(full_config.get("base_model_sha256"), base_hashes, args.model):
            raise SystemExit("Full SFT checkpoint was trained with different base-model files")
        adapter_protocol = {
            "full_checkpoint_path": str(args.full_checkpoint),
            "full_checkpoint_sha256": {p.name: sha256(p) for p in args.full_checkpoint.iterdir()
                                       if p.suffix in {".json", ".safetensors"} and p.name != "checkpoint.json"},
        }
    protocol = {
        "model_path": str(args.model), "model_sha256": base_hashes,
        "manifests": {name: {"sha256": sha256(path), "file": path.name, "selected_utterances": len(rows[name])} for name, path in manifests.items()},
        "normalizer": args.normalizer, "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens, "max_samples": args.max_samples,
        "batch_size": args.batch_size, "device": args.device, "dtype": args.dtype,
        "decode_policy": "en-transcribe-independent;short-greedy-or-beam;long-native-timestamps;no-truncation-v1",
        "seed": 18781,
        **adapter_protocol,
    }
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "run_config.json"
    if config_path.exists():
        if not args.resume:
            raise SystemExit(f"Existing run: {out}. Use --resume or a new --output-dir.")
        stored_protocol = json.loads(config_path.read_text())["protocol"]
        # Allow relocation only: model, adapter, and manifest content hashes must still match.
        def content_protocol(value):
            return {key: val for key, val in value.items() if key not in {"model_path", "adapter_path", "soft_prompt_path", "full_checkpoint_path"}}
        if content_protocol(stored_protocol) != content_protocol(protocol):
            raise SystemExit("Resume configuration changed; use a new output directory.")
        protocol = stored_protocol  # Preserve the paths recorded by the original run.
    elif args.resume:
        raise SystemExit("Cannot resume: run_config.json does not exist")
    elif (out / "summary.json").exists() or any(out.glob("*.predictions.jsonl")) or any(out.glob("*.hyp.jsonl")):
        raise SystemExit("Existing results lack a compatible run_config.json; preserve them and use a new directory")
    else:
        write_json(config_path, {"started_at_utc": datetime.now(timezone.utc).isoformat(), "protocol": protocol})

    config = json.loads(config_path.read_text())
    summary = {
        "run_name": args.run_name, "status": "running", "started_at_utc": config["started_at_utc"],
        "protocol": protocol,
        "environment": {
            "device": args.device, "machine": platform.platform(), "python": sys.version,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "jiwer": version("jiwer"), "scipy": scipy.__version__,
            "soundfile": soundfile.__version__, "numpy": numpy.__version__,
            "peft": version("peft") if args.adapter and not adapterhub else None,
            "adapters": version("adapters") if adapterhub else None,
        },
        "datasets": {}, "baseline_summary": str(args.baseline_summary.resolve()) if args.baseline_summary else None,
    }
    if args.baseline_summary:
        # Fail before inference if evaluation settings do not match the baseline.
        probe = dict(summary)
        probe["datasets"] = {name: {"domain": DATASETS[name][0], "wer_percent": 0} for name in args.datasets}
        compare_baseline(probe, args.baseline_summary)
    print(f"Loading {args.model} on {args.device}, {args.dtype}; batch={args.batch_size}", flush=True)
    started = time.perf_counter()
    if adapterhub:
        from scripts.adapter_model import load_whisper_with_adapter
        processor, model, name = load_whisper_with_adapter(str(args.model), args.adapter, dtype=dtype)
        summary["active_adapter"] = name
    else:
        processor = WhisperProcessor.from_pretrained(str(args.model), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(args.full_checkpoint or args.model), local_files_only=True,
            use_safetensors=True if args.full_checkpoint else base_uses_safetensors,
            dtype=dtype, attn_implementation="sdpa",
        )
    model = model.to(args.device).eval()
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    if args.adapter and not adapterhub:
        try:
            from scripts.asr_common import patch_peft_torchao
            patch_peft_torchao()
            from peft import PeftModel
        except ImportError as error:
            raise SystemExit(f"PEFT adapter loading requires a compatible peft installation: {error}")
        model = PeftModel.from_pretrained(model, str(args.adapter)).eval()
        if args.attention_scales is not None:
            from scripts.attention_gates import AttentionGates, check_logit_activity
            gates = AttentionGates(model)
            summary["attention_gate_audit"] = gates.audit()
            if args.verify_attention_gates:
                samples = rows["l2_val_dual"][:3]
                audio = [load_audio(ROOT / row["audio"])[0] for row in samples]
                features = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt",
                                                       return_attention_mask=True)
                prefix_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe", no_timestamps=True)
                prefix = [model.config.decoder_start_token_id] + [token for _, token in prefix_ids]
                decoder_ids = torch.tensor([prefix] * len(samples), device=args.device)
                inputs = features.input_features.to(device=args.device, dtype=dtype)
                mask = features.attention_mask.to(args.device)
                with torch.inference_mode():
                    def logits():
                        return model(input_features=inputs, attention_mask=mask, decoder_input_ids=decoder_ids,
                                     use_cache=False).logits
                    checks = check_logit_activity(model, gates, logits)
                checks["sample_ids"] = [row["id"] for row in samples]
                summary["attention_gate_verification"] = checks
            gates.apply(args.attention_scales)
        if not hasattr(model, "merge_and_unload"):
            raise SystemExit("This PEFT adapter cannot be merged; dedicated loading/generation support is required")
        model = model.merge_and_unload().eval()
    if args.soft_prompt:
        from scripts.soft_prompt import load_soft_prompt
        model = load_soft_prompt(model, args.soft_prompt).eval()
    summary["model_parameters"] = sum(p.numel() for p in model.parameters())
    summary["model_load_seconds"] = time.perf_counter() - started
    normalizer = (
        EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
        if args.normalizer == "english" else BasicTextNormalizer()
    )
    # Never pass manifest reference text to the processor or model.
    for name in args.datasets:
        summary["datasets"][name] = evaluate_dataset(
            name, rows[name], out, model, processor, normalizer, torch, args, dtype,
        )
        write_json(out / "summary.json", summary)
        write_markdown(out / "RESULTS.md", summary)
    if args.baseline_summary:
        summary["comparison"] = compare_baseline(summary, args.baseline_summary)
    summary["status"] = "complete"
    summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "summary.json", summary)
    write_markdown(out / "RESULTS.md", summary)
    print(f"Results: {out / 'RESULTS.md'}", flush=True)


if __name__ == "__main__":
    main()
