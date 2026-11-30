"""Paired source-batch comparison, then optional frozen 556-row qualification of the isolated worker."""
import argparse
import json
from pathlib import Path
import sys
import time

import psutil
from filelock import FileLock, Timeout
import native_bounded_reporting as base
import native_offloaded_reporting_probe as native
import pinned_reporting_worker as candidate


AREA = candidate.AREA
SPEC = native.HERE.parent/"whisper-l2arctic-peft/protocols/sequential_18781/relocated_reporting_qualification.json"
SETS = ("libri_test_clean", "libri_test_other")
IMPL = (candidate.HERE/"pinned_reporting_cache.py", Path(candidate.__file__), Path(__file__), base.EVAL)


def stamp():
    return {path.name: base.sha(path) for path in IMPL}


def case_name(case):
    long = any(v.get("long_recording_ids") for v in case["datasets"].values())
    return case["method"] + ("-source-long" if long else "-prefix")


def compare(path, source, ids, sha):
    if base.sha(source) != sha:
        raise ValueError(f"Ordinary source fingerprint changed: {source}")
    actual = base.records(path)
    ref = {row["id"]: row for row in base.records(source)}
    if [a["id"] for a in actual] != ids:
        raise ValueError(f"Qualification order changed: {path}")
    for row in actual:
        for key in native.KEYS:
            if row[key] != ref[row["id"]][key]:
                raise ValueError(f"{path} {row['id']}: mismatch in {key}")
    return {"rows": len(actual), "ordinary_sha256": sha, "pinned_sha256": base.sha(path),
            "words": sum(len(r["reference_normalized"].split()) for r in actual),
            "word_errors": sum(r[k] for r in actual for k in ("substitutions", "deletions", "insertions"))}


def configure(case, paired):
    name = case_name(case)
    long = name.endswith("-source-long")
    archive_name = "verified-" + ("source-long-" if long else "") + case["method"] + ".json"
    receipt_path = native.QUAL/archive_name
    if base.sha(receipt_path) != case["native_receipt_sha256"]:
        raise ValueError(f"Archived evidence changed: {receipt_path}")
    previous = base.read(receipt_path)
    control = Path(previous["output"])
    proto = base.read(control/"run_config.json")["protocol"]
    out = AREA/("paired" if paired else name)/str(time.time_ns())
    out.mkdir(parents=True)
    args = ["--model", str(native.PROJECT/"models/whisper-small"), "--offline", "--device", "cuda",
            "--dtype", "float16", "--batch-size", "32", "--max-new-tokens", "424", "--num-beams", "1",
            "--datasets", *case["datasets"], "--max-samples", "32" if paired or not long else "34",
            "--output-dir", str(out)]
    for flag, key in (("--adapter", "adapter_path"), ("--soft-prompt", "soft_prompt_path"),
                      ("--full-checkpoint", "full_checkpoint_path")):
        if key in proto:
            args.extend([flag, proto[key]])
    cohort_ids = {}
    sources = {}
    manifests = {}
    for dataset, details in case["datasets"].items():
        ordinary = (Path(previous["reference"]) if "reference" in previous else
                    Path(previous["qualified_source_subsets"][dataset]["native_or_archived_match_reference"]))
        file = dataset+".predictions.jsonl"
        sources[dataset] = ordinary/file
        cohort_ids[dataset] = [r["id"] for r in base.records(control/file)]
        if paired:
            cohort_ids[dataset] = cohort_ids[dataset][:32]
        if long:
            subset = Path(base.read(control/"qualification_manifests.json")[dataset])
            rows = base.records(subset)
            if paired:
                rows = rows[:32]
            if [r["id"] for r in rows] != cohort_ids[dataset]:
                raise ValueError("Original physical batch or long ID changed")
            target = out/(dataset+".jsonl")
            target.write_bytes("".join(json.dumps(row)+"\n" for row in rows).encode())
            manifests[dataset] = str(target)
        if not paired and len(cohort_ids[dataset]) != details["rows"]:
            raise ValueError("Wrong qualifying cohort")
    if manifests:
        base.save(out/"qualification_manifests.json", manifests)
    base.save(out/"candidate_settings.json", {"mode": "paired" if paired else "qualification",
                                             "deadline_seconds": 360 if paired else 480})
    return out, args, sources, cohort_ids, proto, control


def run_case(case, free, paired):
    out, args, sources, ids, proto, control = configure(case, paired)
    cap = min(native.MAX_CAP, free-base.MARGIN)
    base.HISTORY = AREA
    code, attempt = base.attempt(args, cap, free, "pinned-AB" if paired else "pinned-"+case_name(case),
                                 qualification=True, worker_file=candidate.__file__, mode_name="pinned-probe")
    if code:
        return code
    summary = base.read(out/"summary.json")
    expected = base.read(control/"summary.json")
    if (summary["status"] != "complete" or summary["environment"] != expected["environment"] or
            any(summary["protocol"].get(k) != proto.get(k) for k in
                ("model_sha256", "adapter_sha256", "soft_prompt_sha256", "full_checkpoint_sha256", "dtype",
                 "device", "normalizer", "num_beams", "max_new_tokens", "batch_size", "decode_policy"))):
        raise ValueError("Wrong model, environment or decode configuration")
    results = {key: compare(out/(key+".predictions.jsonl"), source, ids[key],
                            case["datasets"][key]["ordinary_reference_sha256"]) for key, source in sources.items()}
    activity = base.read(out/"pinned_activity.json")
    expected_batches = len(results) if paired else sum(1+len(c.get("long_recording_ids", []))
                                                       for c in case["datasets"].values())
    if len(activity["batches"]) != expected_batches:
        raise ValueError("Qualification physical batch boundaries changed")
    record = {"folder": str(out), "attempt": attempt, "implementation": stamp(), "datasets": results,
              "activity": activity, "rows": sum(v["rows"] for v in results.values())}
    if paired:
        times = {mode: [batch["paths"][mode]["seconds"] for batch in activity["batches"]]
                 for mode in ("pageable", "pinned")}
        ratios = [a/b for a,b in zip(times["pageable"], times["pinned"])]
        speedup = sum(times["pageable"])/sum(times["pinned"])
        record.update(seconds=times, speedup=speedup, batch_speedups=ratios,
                      eligible=speedup >= 1.5 and min(ratios) >= 1.1)
        receipt = AREA/"paired-result.json"
    else:
        peak = max(batch["paths"]["pinned"]["peak_allocated_mib"] for batch in activity["batches"])
        record["peak_mib"] = peak
        receipt = AREA/("verified-"+case_name(case)+".json")
    base.save(out/"candidate_result.json", record)
    base.save(receipt, record)
    print("PINNED RESULT", receipt, record["rows"], record.get("seconds", {}), record.get("speedup"), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "ab", "qualify"), default="plan")
    parser.add_argument("--case", help="One named frozen case during full qualification")
    parser.add_argument("--lock-timeout", type=float, default=0)
    options = parser.parse_args()
    spec = base.read(SPEC)
    cases = {case_name(c): c for c in spec["verification"]}
    if options.mode == "plan":
        print(json.dumps({"cases": {k:v["exact_matched_rows"] for k,v in cases.items()},
                          "ab": "same pooled prompt: original first 32 LibriSpeech test-clean and test-other",
                          "transport": stamp(), "minimum_speedup": 1.5, "minimum_per_batch": 1.1}, indent=2))
        return 0
    if options.mode == "ab":
        case = cases["prompt-source-long"]
    else:
        paired = base.read(AREA/"paired-result.json")
        if not paired["eligible"] or paired["implementation"] != stamp():
            raise ValueError("A/B parity and speed qualification required first")
        if options.case not in cases:
            parser.error("--qualify requires one --case")
        case = cases[options.case]
    try:
        with FileLock(str(native.HERE/"gpu.lock"), timeout=options.lock_timeout):
            free = base.free_mib()
            if free < 1850 or free >= 3116 or psutil.virtual_memory().available < 6000*2**20:
                print("Capacity outside the low-memory qualification slot:", free, flush=True)
                return base.BUSY
            return run_case(case, free, options.mode == "ab")
    except Timeout:
        return base.BUSY


if __name__ == "__main__":
    raise SystemExit(main())
