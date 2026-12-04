"""Qualify host-relocated Whisper decoding using paired local controls over 556 recordings.

Run --qualify under the same interpreter and GPU as the sequential reporting controller.
--verify rechecks the local prediction files on CPU. --plan prints the frozen cohorts.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version

import bounded_sequential_reporting as bounded
import eval_whisper as evaluator
import redecode_sequential_method_ranking as ranking
from seqbn_generation_cache import offload_validation_cross_cache


PROJECT = bounded.PROJECT
PROTOCOL = PROJECT / "protocols/sequential_18781/relocated_reporting_qualification.json"
EVIDENCE = bounded.HISTORY / "relocated"
MODULE = Path(__file__).resolve()
TRANSPORT = MODULE.with_name("seqbn_generation_cache.py")
MIN_FREE = 1850
MAX_CAP = 1950
MIN_HOST = 6000
FIELDS = ("id", "reference", "hypothesis", "reference_normalized", "hypothesis_normalized",
          "generation_limit_reached", "hits", "substitutions", "deletions", "insertions")


def digest_ids(ids):
    return hashlib.sha256("".join(name+"\n" for name in ids).encode()).hexdigest()


def read_protocol():
    protocol = bounded.read(PROTOCOL)
    if (bounded.sha(bounded.EVAL) != protocol["frozen_evaluator_sha256"]
            or bounded.sha(TRANSPORT) != protocol["transport_sha256"]):
        raise ValueError("Frozen evaluator or cache transport changed")
    cases = protocol["verification"]
    if (protocol["compared_fields"] != list(FIELDS) or len(cases) != 8
            or sum(case["exact_matched_rows"] for case in cases) != 556
            or protocol["records_checked_with_overlapping_cohorts"] != 556):
        raise ValueError("Incomplete relocation protocol")
    return protocol


def select(manifest, cohort):
    """Keep one full original physical batch followed by the named long singletons."""
    by_id = {r["id"]: r for r in manifest}
    if len(by_id) != len(manifest):
        raise ValueError("Duplicate recording ID in manifest")
    long_ids = cohort.get("long_recording_ids", [])
    rows = manifest[:32] + [by_id[name] for name in long_ids]
    ids = [r["id"] for r in rows]
    if (len(ids) != cohort["rows"] or len(ids) != len(set(ids))
            or digest_ids(ids) != cohort["ordered_recording_ids_sha256"]
            or any(r["duration"] > 30 for r in rows[:32])
            or any(r["duration"] <= 30 for r in rows[32:])):
        raise ValueError("Qualification cohort or physical batch shape changed")
    return rows


def compare_rows(ordinary, relocated, cohort):
    ids = [r["id"] for r in relocated]
    if len(ids) != cohort["rows"] or digest_ids(ids) != cohort["ordered_recording_ids_sha256"]:
        raise ValueError("Relocated prediction count or recording order differs")
    by_id = {r["id"]: r for r in ordinary}
    if len(by_id) != len(ordinary):
        raise ValueError("Duplicate ordinary recording ID")
    positions = {row["id"]: i for i, row in enumerate(ordinary)}
    selected = [positions[name] for name in ids]
    if selected[:32] != list(range(32)) or selected[32:] != sorted(selected[32:]):
        raise ValueError("Ordinary reference recording order differs")
    for i, row in enumerate(relocated):
        reference = by_id[row["id"]]
        if ((row["duration_seconds"] > 30) != (i >= 32)
                or row["duration_seconds"] != reference["duration_seconds"]):
            raise ValueError(f"Unexpected physical batch membership for {row['id']}")
        for key in FIELDS:
            if row[key] != reference[key]:
                raise ValueError(f"{row['id']}: {key} differs")
    words = sum(len(r["reference_normalized"].split()) for r in relocated)
    errors = sum(r["substitutions"]+r["deletions"]+r["insertions"] for r in relocated)
    if words != cohort["reference_words"]:
        raise ValueError("Reference word total differs from the frozen cohort")
    return {"rows": len(ids), "reference_words": words, "word_errors": errors,
            "ordered_recording_ids_sha256": digest_ids(ids)}


@contextmanager
def park_decoder(model, torch):
    decoder = model.model.decoder
    params = tuple(dict.fromkeys([*decoder.parameters(), *model.proj_out.parameters()]))

    def move(device):
        with torch.inference_mode(False), torch.no_grad():
            for param in params:
                if param.device.type != device:
                    param.data = param.detach().to(device)
            for module in decoder.modules():
                for name, value in module._buffers.items():
                    if value is not None and value.device.type != device:
                        module._buffers[name] = value.to(device)

    def before_encoder(module, inputs):
        move("cpu")
        torch.cuda.empty_cache()

    def after_encoder(module, inputs, output):
        torch.cuda.empty_cache()
        move("cuda")

    left = model.model.encoder.register_forward_pre_hook(before_encoder)
    try:
        right = model.model.encoder.register_forward_hook(after_encoder)
        try:
            yield
        finally:
            right.remove()
    finally:
        left.remove()


def worker(cap, receipt, args):
    import torch
    qualification = "--max-samples" in args
    out = bounded.fixed_args(args, qualification).resolve()
    if qualification:
        if not out.is_relative_to(EVIDENCE.resolve()):
            raise ValueError("Qualification output must be inside its evidence directory")
        for name in bounded.read(out/"datasets.json"):
            manifest = out.parent/"manifests"/(name+".jsonl")
            evaluator.DATASETS[name] = (evaluator.DATASETS[name][0], str(manifest))
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap*2**20 / torch.cuda.get_device_properties(0).total_memory)
        original = evaluator.transcribe_batch
        traffic = dict(batches=0, prefills=0, restored_bytes=0, inference_seconds=0.0, peak_live_bytes=0)

        def transcribe(model, *a, **kw):
            if (receipt.parent/"yield-to-ordinary").exists():
                raise RuntimeError("Reporting capacity recovered; resume at the preceding physical batch boundary")
            started = time.perf_counter()
            torch.cuda.empty_cache()
            with park_decoder(model, torch), offload_validation_cross_cache(model, minimum_batch=1) as activity:
                result = original(model, *a, **kw)
            if not activity["prefills"]:
                raise RuntimeError("Cross-attention cache relocation did not activate")
            traffic["batches"] += 1
            for key in ("prefills", "restored_bytes"):
                traffic[key] += activity[key]
            traffic["inference_seconds"] += time.perf_counter()-started
            traffic["peak_live_bytes"] = max(traffic["peak_live_bytes"], torch.cuda.max_memory_allocated())
            bounded.save(receipt.parent/"cache-activity.json", traffic)
            bounded.save(out/"offload_traffic.json", traffic)
            return result

        evaluator.transcribe_batch = transcribe
    sys.argv = [str(bounded.EVAL), *args]
    evaluator.main()


def case_name(case):
    suffix = "source-long" if any("long_recording_ids" in c for c in case["datasets"].values()) else "prefix"
    return f"{case['method']}-{suffix}"


def signature():
    packages = {}
    for package in ("torch", "transformers", "peft", "adapters", "jiwer", "numpy", "soundfile", "scipy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    dependencies = ("adapter_model.py", "asr_common.py", "model_snapshot.py", "training_checkpoint.py",
                    "soft_prompt.py", "sequential_deployments.py")
    files = [PROTOCOL, bounded.EVAL, TRANSPORT, MODULE, Path(bounded.__file__), Path(ranking.__file__)]
    files.extend(MODULE.with_name(name) for name in dependencies)
    env_keys = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "PYTHONPATH")
    return {"files": {path.name: bounded.sha(path) for path in files}, "executable": str(Path(sys.executable).resolve()),
            "environment": [platform.node(), platform.platform(), sys.version, packages],
            "environment_overrides": {name: os.getenv(name) for name in env_keys},
            "allocator": bounded.ALLOC_CONF}


def gpu_signature():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        timeout=3, text=True).strip()


def cap_for(free, peak):
    import psutil
    cap = min(MAX_CAP, free-bounded.MARGIN)
    if free < MIN_FREE or cap < math.ceil(peak)+96 or psutil.virtual_memory().available < MIN_HOST*2**20:
        return None
    return cap


def prepare_case(case, area):
    manifests = area/"manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for name, cohort in case["datasets"].items():
        source = PROJECT/"data"/evaluator.DATASETS[name][1]
        rows = select(bounded.records(source), cohort)
        target = manifests/(name+".jsonl")
        content = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows).encode("utf-8")
        if target.exists() and target.read_bytes() != content:
            raise ValueError(f"Changed manifest at {target}")
        if not target.exists():
            target.write_bytes(content)


def case_args(case, folder):
    rows = {c["rows"] for c in case["datasets"].values()}
    if len(rows) != 1:
        raise ValueError("Qualification cohort sizes differ within a case")
    args = ["--model", str(PROJECT/"models/whisper-small"), "--offline", "--device", "cuda", "--dtype", "float16",
            "--batch-size", "32", "--max-new-tokens", "424", "--num-beams", "1", "--datasets", *case["datasets"],
            "--max-samples", str(rows.pop()), "--output-dir", str(folder)]
    if case["method"] != "base":
        spec = ranking.pooled_spec(case["method"])
        if spec is None:
            raise FileNotFoundError(f"Missing selected pooled {case['method']} checkpoint")
        args.extend([ranking.study.FLAGS[spec["kind"]], str(PROJECT/spec["checkpoint"])])
    return args


def verify_case(case, ordinary, relocated):
    control, observed = (bounded.read(path/"summary.json") for path in (ordinary, relocated))
    if (control["status"] != "complete" or observed["status"] != "complete"
            or control["environment"] != observed["environment"] or control["protocol"] != observed["protocol"]):
        raise ValueError(f"Different runtime, protocol or checkpoint in {case_name(case)}")
    proto = observed["protocol"]
    if (proto["device"], proto["dtype"], proto["batch_size"], proto["max_new_tokens"], proto["num_beams"],
            proto["normalizer"]) != ("cuda", "float16", 32, 424, 1, "english"):
        raise ValueError("Qualification used a different decode configuration")
    archive = ranking.archived(None if case["method"] == "base" else case["method"], "dev")["protocol"]
    for key in ("model_sha256", *ranking.study.FINGERPRINT.values()):
        if proto.get(key) != archive.get(key):
            raise ValueError(f"Incorrect pooled model fingerprint for {case_name(case)}: {key}")
    results = {}
    for name, cohort in case["datasets"].items():
        manifest = relocated.parent/"manifests"/(name+".jsonl")
        if proto["manifests"][name]["sha256"] != bounded.sha(manifest):
            raise ValueError(f"Qualification manifest changed: {name}")
        prediction = name+".predictions.jsonl"
        ordinary_rows = bounded.records(ordinary/prediction)
        relocated_rows = bounded.records(relocated/prediction)
        if len(ordinary_rows) != cohort["rows"]:
            raise ValueError("Ordinary qualification produced an unexpected number of recordings")
        result = compare_rows(ordinary_rows, relocated_rows, cohort)
        metrics = bounded.read(relocated/(name+".metrics.json"))
        result.update(ordinary_predictions_sha256=bounded.sha(ordinary/prediction),
                      relocated_predictions_sha256=bounded.sha(relocated/prediction),
                      peak_mib=metrics["cuda_peak_allocated_bytes_this_session"]/2**20)
        results[name] = result
    activity = bounded.read(relocated/"offload_traffic.json")
    expected_batches = sum(1+len(c.get("long_recording_ids", [])) for c in case["datasets"].values())
    if activity["batches"] != expected_batches or min(activity[k] for k in ("prefills", "restored_bytes", "peak_live_bytes")) <= 0:
        raise ValueError("Incomplete cache transport evidence")
    return results


def proof_area(identity, gpu):
    key = hashlib.sha256(json.dumps([identity, gpu], sort_keys=True).encode()).hexdigest()
    return EVIDENCE/key


def qualify_case(case, area, peak):
    """Keep only completed, verified candidates eligible; retries receive new output directories."""
    area.mkdir(parents=True, exist_ok=True)
    prepare_case(case, area)
    folders = {}
    for mode in ("ordinary", "relocated"):
        pointer = area/(mode+".json")
        if pointer.is_file():
            folders[mode] = area/bounded.read(pointer)["folder"]
            continue
        free = bounded.free_mib()
        cap = None if mode == "ordinary" else cap_for(free, peak)
        if (mode == "ordinary" and free < bounded.ORDINARY) or (mode == "relocated" and cap is None):
            return bounded.BUSY
        folder = area/f"{mode}-{time.time_ns()}"
        folder.mkdir()
        bounded.save(folder/"datasets.json", list(case["datasets"]))
        args = case_args(case, folder)
        code, _ = bounded.attempt(args, cap, free, mode+"-qualification", qualification=True,
                                  worker_file=MODULE, mode_name=mode+"-qualification")
        if code:
            return code
        if bounded.read(folder/"summary.json")["status"] != "complete":
            raise ValueError(f"Incomplete qualification: {folder}")
        bounded.save(pointer, {"folder": folder.name})
        folders[mode] = folder
    verify_case(case, folders["ordinary"], folders["relocated"])
    return 0


def collect(protocol, area):
    cases = {}
    for case in protocol["verification"]:
        directory = area/case_name(case)
        ordinary, relocated = (directory/bounded.read(directory/(mode+".json"))["folder"]
                               for mode in ("ordinary", "relocated"))
        cases[case_name(case)] = verify_case(case, ordinary, relocated)
    rows = sum(result["rows"] for datasets in cases.values() for result in datasets.values())
    if rows != 556:
        raise ValueError("Incomplete local qualification")
    peak = max(result["peak_mib"] for datasets in cases.values() for result in datasets.values())
    return {"cases": cases, "compared_recordings": rows, "maximum_observed_peak_mib": peak}


def qualify(protocol, gpu_lock, wait):
    from filelock import FileLock
    identity = signature()
    gpu = gpu_signature()
    area = proof_area(identity, gpu)
    for case in protocol["verification"]:
        while True:
            with FileLock(str(gpu_lock)):
                if gpu_signature() != gpu:
                    raise ValueError("CUDA device or driver changed during qualification")
                code = qualify_case(case, area/case_name(case), protocol["maximum_observed_peak_mib"])
            if code != bounded.BUSY or not wait:
                break
            time.sleep(30)
        if code:
            return code
    with FileLock(str(gpu_lock)):
        result = collect(protocol, area)
        bounded.save(area/"verified.json", dict(result, signature=identity, gpu=gpu))
        bounded.save(EVIDENCE/"current.json", {"area": area.name, "sha256": bounded.sha(area/"verified.json")})
    print(f"Verified {result['compared_recordings']} local paired recordings. Evidence: {area}", flush=True)
    return 0


def verified(protocol, verify_outputs=False, verify_gpu=True):
    pointer = EVIDENCE/"current.json"
    if not pointer.is_file():
        raise RuntimeError("Run relocated_sequential_reporting.py --qualify before requesting cache relocation")
    current = bounded.read(pointer)
    area = EVIDENCE/current["area"]
    receipt = area/"verified.json"
    if not receipt.is_file() or bounded.sha(receipt) != current["sha256"]:
        raise ValueError("Local qualification receipt changed")
    proof = bounded.read(receipt)
    identity = signature()
    if (proof_area(identity, proof["gpu"]) != area or proof["signature"] != identity
            or proof["compared_recordings"] != 556):
        raise ValueError("Local qualification is stale for this runtime or implementation")
    if verify_gpu and gpu_signature() != proof["gpu"]:
        raise ValueError("Local qualification is for a different GPU or driver")
    if verify_outputs:
        regenerated = collect(protocol, area)
        if any(proof[k] != value for k, value in regenerated.items()):
            raise ValueError("Raw predictions, qualified metrics, or transport evidence changed")
    return proof


def run_locked(args, free, log=None):
    """Called only when ordinary and allocator-capped reporting cannot fit."""
    protocol = read_protocol()
    if not cap_for(free, protocol["maximum_observed_peak_mib"]):
        return bounded.BUSY
    proof = verified(protocol)
    cap = cap_for(free, proof["maximum_observed_peak_mib"])
    if not cap:
        return bounded.BUSY
    out = bounded.fixed_args(args).resolve()
    key = hashlib.sha256(str(out).encode()).hexdigest()
    retry = EVIDENCE/"retry"/(key+".json")
    if retry.exists():
        last = bounded.read(retry)
        if time.time()-last["time"] < 120 and free < last["free_mib"]+64:
            return bounded.BUSY
    code, _ = bounded.attempt(args, cap, free, "cross-kv-decode", public_log=log,
                              worker_file=MODULE, mode_name="relocated")
    if code == bounded.BUSY:
        bounded.save(retry, {"time": time.time(), "free_mib": free})
    return code


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "_worker":
        receipt = Path(sys.argv[3])
        try:
            worker(int(sys.argv[2]), receipt, sys.argv[4:])
        except BaseException as error:
            bounded.save(receipt, {"type": type(error).__name__, "message": str(error)})
            raise
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="Show frozen coverage without accessing a GPU")
    action.add_argument("--qualify", action="store_true", help="Run all ordinary and relocated local controls")
    action.add_argument("--verify", action="store_true", help="Replay comparisons from persisted files on CPU")
    parser.add_argument("--gpu-lock", type=Path, default=bounded.STUDY/".gpu.lock")
    parser.add_argument("--wait", action="store_true", help="Release and retry when capacity is insufficient")
    options = parser.parse_args()
    protocol = read_protocol()
    if options.plan:
        print(json.dumps({case_name(c): c["exact_matched_rows"] for c in protocol["verification"]}, indent=2))
        return 0
    if options.verify:
        proof = verified(protocol, verify_outputs=True, verify_gpu=False)
        print(f"Reverified {proof['compared_recordings']} paired recording comparisons.")
        return 0
    options.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
    return qualify(protocol, options.gpu_lock, options.wait)


if __name__ == "__main__":
    raise SystemExit(main())
