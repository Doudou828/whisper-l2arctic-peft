"""Isolated paired timing and qualification worker for single-stream pinned Whisper cache transport."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

import psutil
import native_bounded_reporting as base
from pinned_reporting_cache import PinnedBank, pinned_cross_cache
from seqbn_generation_cache import offload_validation_cross_cache


HERE = Path(__file__).resolve().parent
AREA = HERE/"pinned_reporting_evidence"
EVALUATOR_SHA = "8430fd4a4012ec37759272c1a88267b41553704d4480aa2498a2a79edfcc000d"
SHUTDOWN = threading.Event()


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
    def before(module, inputs):
        move("cpu")
        torch.cuda.empty_cache()
    def after(module, inputs, output):
        torch.cuda.empty_cache()
        move("cuda")
    left = model.model.encoder.register_forward_pre_hook(before)
    try:
        right = model.model.encoder.register_forward_hook(after)
        try:
            yield
        finally:
            right.remove()
    finally:
        left.remove()


def monitor(receipt, deadline):
    expires = time.monotonic()+deadline if deadline else float("inf")
    while not SHUTDOWN.wait(1):
        if psutil.virtual_memory().available < 3000*2**20 or time.monotonic() > expires:
            base.save(receipt, {"type": "ResourceLimit", "message": "Pinned diagnostic host memory or time limit"})
            os._exit(75)


def worker(cap, receipt, args):
    import torch
    out = base.fixed_args(args, qualification="--max-samples" in args).resolve()
    if not out.is_relative_to(AREA.resolve()):
        raise ValueError("Isolated worker accepts only its dedicated experiment directory")
    settings = base.read(out/"candidate_settings.json")
    paired = settings["mode"] == "paired"
    if settings["mode"] not in {"paired", "qualification"} or base.sha(base.EVAL) != EVALUATOR_SHA:
        raise ValueError("Unexpected pinned experiment mode or evaluator")
    if psutil.virtual_memory().available < 6000*2**20:
        raise MemoryError("Less than 6000 MiB available host memory before decoder startup")
    threading.Thread(target=monitor, args=(receipt, settings["deadline_seconds"]), daemon=True).start()
    torch.cuda.set_per_process_memory_fraction(cap*2**20 / torch.cuda.get_device_properties(0).total_memory)
    spec = importlib.util.spec_from_file_location("pinned_frozen_evaluator", base.EVAL)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    subsets = out/"qualification_manifests.json"
    if subsets.exists():
        for name, path in base.read(subsets).items():
            evaluator.DATASETS[name] = evaluator.DATASETS[name][0], path
    original = evaluator.transcribe_batch
    report = {"batches": [], "implementation": {p.name: base.sha(p) for p in
              (Path(__file__), HERE/"pinned_reporting_cache.py", HERE/"seqbn_generation_cache.py", base.EVAL)}}
    bank = PinnedBank()

    def transcribe(model, processor, audios, *rest):
        is_long = any(len(audio) > 480000 for audio in audios)
        repeat = ["pageable", "pinned"] if len(report["batches"]) % 2 == 0 else ["pinned", "pageable"]
        modes = repeat if paired else ["pinned"]
        observed = {}
        stats = {}
        for mode in modes:
            tokens = []
            generate = model.generate
            had_instance_generate = "generate" in vars(model)
            instance_generate = vars(model).get("generate")
            def capture(*a, **kw):
                result = generate(*a, **kw)
                tokens.append(result.detach().cpu().contiguous())
                return result
            torch.cuda.synchronize()
            t = time.perf_counter()
            torch.cuda.empty_cache()
            use_pinned = mode == "pinned" and not is_long
            context = pinned_cross_cache(model, bank, torch) if use_pinned else offload_validation_cross_cache(model, minimum_batch=1)
            if paired:
                model.generate = capture
            try:
                with park_decoder(model, torch), context as traffic:
                    result = original(model, processor, audios, *rest)
                torch.cuda.synchronize()
            finally:
                if paired:
                    if had_instance_generate:
                        model.generate = instance_generate
                    else:
                        del model.generate
            if not traffic["prefills"]:
                raise RuntimeError(f"{mode} cache transport did not activate")
            seconds = time.perf_counter()-t
            if paired and len(tokens) != 1:
                raise RuntimeError("Expected one frozen model.generate call")
            token_sha = hashlib.sha256(tokens[0].numpy().tobytes()).hexdigest() if paired else None
            observed[mode] = (result, token_sha)
            stats[mode] = dict(traffic, seconds=seconds, token_sha256=token_sha, host_pinned_bytes=bank.bytes,
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                               peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                               host_available_mib=psutil.virtual_memory().available/2**20)
        if paired and (observed["pageable"] != observed["pinned"] or
                       stats["pageable"]["restored_bytes"] != stats["pinned"]["restored_bytes"]):
            raise ValueError("Paired token IDs, transcripts, flags, or transferred byte counts differed")
        report["batches"].append({"size": len(audios), "long": is_long, "order": modes, "paths": stats})
        base.save(out/"pinned_activity.json", report)
        print("PAIRED CACHE" if paired else "PINNED CACHE", json.dumps(report["batches"][-1]), flush=True)
        return observed[modes[-1]][0]

    evaluator.transcribe_batch = transcribe
    sys.argv = [str(base.EVAL), *args]
    try:
        evaluator.main()
    finally:
        SHUTDOWN.set()
        bank.close()


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] != "_worker":
        raise SystemExit("Use the isolated qualification controller")
    receipt = Path(sys.argv[3])
    try:
        worker(int(sys.argv[2]), receipt, sys.argv[4:])
    except BaseException as exc:
        base.save(receipt, {"type": type(exc).__name__, "message": str(exc)})
        raise
