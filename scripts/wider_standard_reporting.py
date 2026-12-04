"""Qualify a wider standard-cache allocator ceiling after a recorded 3,100 MiB decode OOM."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

import bounded_sequential_reporting as bounded
import eval_whisper as evaluator
import redecode_sequential_method_ranking as ranking
import relocated_sequential_reporting as checks


PROTOCOL = bounded.PROJECT/"protocols/sequential_18781/wider_standard_reporting_qualification.json"
AREA = bounded.HISTORY/"wider_standard"
COHORT = "libri_test_clean"
RESERVE = 900


def stress_slice(reference, protocol):
    first, last = protocol["original_one_based_rows"]
    start = first-1
    flags = [row["duration_seconds"] > 30 for row in reference]
    if (len(reference) < last or last-start != 32 or any(flags[start:last])
            or any(bounded.complete_boundary(flags, index) != index for index in (start, last))):
        raise ValueError("Control is not one complete original physical batch")
    rows = reference[start:last]
    if checks.digest_ids([row["id"] for row in rows]) != protocol["ordered_recording_ids_sha256"]:
        raise ValueError("Original stress-control recording order changed")
    return rows


def compare(reference, actual, protocol):
    gold = stress_slice(reference, protocol)
    if list(checks.FIELDS) != protocol["matched_fields"] or len(actual) != 32:
        raise ValueError("Unexpected stress-control field set or length")
    for a, b in zip(gold, actual):
        for key in checks.FIELDS:
            if a[key] != b[key]:
                raise ValueError(f"{a['id']}: {key} differs from ordinary decoding")
    capped = [row["id"] for row in actual if row["generation_limit_reached"]]
    words = sum(len(row["reference_normalized"].split()) for row in actual)
    errors = sum(row["substitutions"]+row["deletions"]+row["insertions"] for row in actual)
    if capped != protocol["exact_generation_limit_ids"] or words != protocol["reference_words"]:
        raise ValueError("Changed 424-token control or reference words")
    return {"rows": len(actual), "generation_limit_ids": capped, "reference_words": words, "word_errors": errors}


def worker(cap, args):
    import torch
    out = bounded.fixed_args(args, qualification=True).resolve()
    if cap not in (3650, 3800) or not out.is_relative_to(AREA.resolve()):
        raise ValueError("Invalid wider standard-cache control")
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    evaluator.DATASETS[COHORT] = (evaluator.DATASETS[COHORT][0], str(out/"original-32.jsonl"))
    sys.argv = [str(bounded.EVAL), *args]
    evaluator.main()


def qualify(cap, free):
    import json
    protocol = bounded.read(PROTOCOL)
    if (bounded.sha(bounded.EVAL) != protocol["fingerprints"]["evaluator"] or
            protocol["source_method"] != "pooled_adapter" or protocol["dataset"] != COHORT):
        raise ValueError("Unexpected frozen stress-control protocol")
    baseline = bounded.STUDY/"common_pooled_adapter_test"
    if not (baseline/"summary.json").is_file():
        return False
    comparison = bounded.read(baseline/"summary.json")
    if comparison["status"] != "complete":
        return False
    details = comparison["protocol"]
    spec = ranking.pooled_spec("adapter")
    if not spec or spec["hashes"] != details["adapter_sha256"]:
        raise ValueError("Pooled encoder adapter does not match its ordinary reference")
    source = baseline/(COHORT+".predictions.jsonl")
    identity = {"portable_runtime": checks.signature(), "gpu": checks.gpu_signature(), "protocol": bounded.sha(PROTOCOL),
                "supervisor": bounded.sha(Path(__file__)), "reference": bounded.sha(source),
                "reference_protocol": bounded.sha(baseline/"run_config.json")}
    for file in AREA.glob("qualified-*.json"):
        old = bounded.read(file)
        if old["identity"] == identity and old["cap_mib"] <= cap:
            return True
    reference = bounded.records(source)
    gold = stress_slice(reference, protocol)
    manifest = bounded.PROJECT/"data"/details["manifests"][COHORT]["file"]
    if bounded.sha(manifest) != details["manifests"][COHORT]["sha256"]:
        raise ValueError("Stress-control source manifest changed")
    first, last = protocol["original_one_based_rows"]
    selected = bounded.records(manifest)[first-1:last]
    if [(r["id"], r["text"]) for r in selected] != [(r["id"], r["reference"]) for r in gold]:
        raise ValueError("Stress-control recordings or references differ from the manifest")
    out = AREA/"controls"/str(time.time_ns())
    out.mkdir(parents=True)
    (out/"original-32.jsonl").write_bytes("".join(json.dumps(r)+"\n" for r in selected).encode())
    args = ["--model", str(bounded.PROJECT/"models/whisper-small"), "--offline", "--device", "cuda",
            "--dtype", "float16", "--batch-size", "32", "--max-new-tokens", "424", "--num-beams", "1",
            "--datasets", COHORT, "--max-samples", "32", "--output-dir", str(out),
            "--adapter", str(bounded.PROJECT/spec["checkpoint"])]
    code, attempt = bounded.attempt(args, cap, free, "wide-standard-hard-control", qualification=True,
                                    worker_file=__file__, mode_name="larger-standard-cap-qualification")
    if code:
        return False
    actual = bounded.read(out/"summary.json")
    if (actual["status"] != "complete" or actual["environment"] != comparison["environment"]
            or any(actual["protocol"][k] != details[k] for k in ("model_sha256", "adapter_sha256", "dtype",
                   "device", "decode_policy", "batch_size", "max_new_tokens", "num_beams", "normalizer"))):
        raise ValueError("Stress-control environment, model or decoding configuration differs")
    results = compare(reference, bounded.records(out/(COHORT+".predictions.jsonl")), protocol)
    if attempt["minimum_sampled_driver_free_mib"] < RESERVE:
        return False
    metrics = bounded.read(out/(COHORT+".metrics.json"))
    bounded.save(AREA/f"qualified-{cap}.json", dict(attempt, identity=identity, parity=results,
                 observed_live_peak_mib=metrics["cuda_peak_allocated_bytes_this_session"]/2**20))
    return True


def hit_cap(record, mode, minimum):
    return (record["mode"] == mode and record.get("returncode", 0) != 0
            and (record.get("cap_mib") or 0) >= minimum and "out of memory" in str(record.get("error", "")).lower())


def run_locked(args, public_log=None, relocated=False):
    """Caller owns the shared GPU lock. Ordinary decoding retains priority."""
    def standard():
        return bounded.run_locked(args, public_log=public_log, relocated=relocated)
    try:
        free = bounded.free_mib()
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return bounded.BUSY
    if free >= bounded.ORDINARY:
        return standard()
    out = bounded.fixed_args(args).resolve()
    attempts = (bounded.read(file) for file in (bounded.HISTORY/"attempts").glob("*/attempt.json"))
    history = [row for row in attempts if Path(row["output"]).resolve() == out]
    if not any(hit_cap(row, "bounded", 3100) for row in history):
        return standard()
    cap = next((cap for cap in (3800, 3650) if free >= cap+RESERVE), None)
    if cap is None:
        repeated = any(row["mode"] == "relocated" and row.get("initial_completed_rows") == row.get("final_completed_rows")
                       and "reporting capacity recovered" in str(row.get("error", "")).lower()
                       and abs(free-row["free_start_mib"]) < 256 for row in history)
        return checks.run_locked(args, free, public_log) if relocated and not repeated else bounded.BUSY
    if any(hit_cap(row, "larger-standard-cap", cap) for row in history) or not qualify(cap, free):
        return bounded.BUSY
    try:
        free = bounded.free_mib()
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return bounded.BUSY
    if free >= bounded.ORDINARY:
        return standard()
    if free < cap+RESERVE:
        return bounded.BUSY
    code, _ = bounded.attempt(args, cap, free, "wide-standard-scientific", public_log=public_log,
                              mode_name="larger-standard-cap")
    return code


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "_worker":
        try:
            worker(int(sys.argv[2]), sys.argv[4:])
        except BaseException as exc:
            bounded.save(Path(sys.argv[3]), {"type": type(exc).__name__, "message": str(exc)})
            raise
    else:
        parser = argparse.ArgumentParser(description="Recheck the stress-control predictions on CPU")
        parser.add_argument("--reference", required=True, type=Path, help="Full ordinary pooled adapter test-clean predictions")
        parser.add_argument("--control", required=True, type=Path, help="All 32 wider-cap control predictions")
        opts = parser.parse_args()
        print(compare(bounded.records(opts.reference), bounded.records(opts.control), bounded.read(PROTOCOL)))
