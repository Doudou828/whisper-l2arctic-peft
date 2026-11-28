"""Run one selected Full FT or soft-prompt stage on native Windows or Linux CUDA."""
import argparse
from pathlib import Path
import os
import platform
import sys

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def portable_paths(value, key=None):
    fields = {"checkpoint", "incoming_checkpoint", "predictions", "attempt",
              "eval_checkpoint_args", "snapshot"}
    if isinstance(value, dict):
        return {name: portable_paths(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [portable_paths(item, key) for item in value]
    if key in fields and isinstance(value, str):
        return value.replace(chr(92), "/")
    return value


def run(method, stage, gpu_lock, memory_placement="device"):
    from scripts import fit_sequential_sft_prompt as fit

    os.chdir(ROOT)
    folder = fit.OUT / method / f"stage{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    gpu_lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(gpu_lock)):
        if (folder / "deployment.json").is_file():
            deployment = fit.read(folder / "deployment.json")
            if fit.sha256(fit.weight_file(deployment)) != deployment["deployed_weights_sha256"]:
                raise ValueError(f"Changed deployed weights at {folder}")
            print(f"Stage already deployed at {folder}")
            return
        attempts = folder / "attempts"
        attempts.mkdir(exist_ok=True)
        number = max((int(p.name) for p in attempts.iterdir() if p.name.isdigit()), default=0) + 1
        attempt = attempts / f"{number:03d}"
        attempt.mkdir()
        write = fit.write_json

        def write_receipt(path, data):
            if path.name == "deployment.json":
                for pointer in attempt.rglob("current.json"):
                    old = fit.read(pointer)
                    if old != portable_paths(old):
                        write(pointer, portable_paths(old))
            write(path, portable_paths(data))

        fit.write_json = write_receipt
        write(attempt / "execution_protocol.json", {
            "platform": platform.platform(), "torch": fit.torch.__version__,
            "transformers": fit.transformers.__version__, "validation_dtype": "float32",
            "validation_batch": 16, "protocol_sha256": fit.sha256(fit.OUT / "protocol.json"),
            "entrypoint_sha256": fit.sha256(Path(__file__)),
            "memory_placement": memory_placement,
        })
        original = (fit.validation, fit.torch.optim.AdamW, fit.torch.nn.utils.clip_grad_norm_)
        try:
            if memory_placement == "pinned":
                from scripts.sequential_memory_placement import install, module_sha256
                proof_path = fit.OUT / f"memory_placement_{method}_verified.json"
                proof = fit.read(proof_path)
                if proof["method"] != method or proof["status"] != "pass" or proof["module_sha256"] != module_sha256(method):
                    raise ValueError(f"Memory-placement verification failed for {method}")
                write(attempt / "low_memory_protocol.json", {
                    "code_sha256": proof["module_sha256"], "verification_sha256": fit.sha256(proof_path),
                    "effective_batch": 16, "native_microbatch": 4 if method=="prompt" else 1,
                    "validation_dtype": "float32", "validation_batch": 16, "max_new_tokens": 424,
                })
                install(fit, method, stage, attempt)
            fit.train_stage(method, stage, attempt)
        finally:
            fit.validation, fit.torch.optim.AdamW, fit.torch.nn.utils.clip_grad_norm_ = original
            fit.write_json = write


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("sft", "prompt"))
    parser.add_argument("stage", choices=(1, 2, 3), type=int)
    parser.add_argument("--memory-placement", choices=("device","pinned"), default="device",
                        help="The pinned mode requires a verified native stage-1 comparison for this method.")
    parser.add_argument("--gpu-lock", type=Path,
                        default=ROOT / "runs/sequential-method-ranking-18781/.gpu.lock")
    args = parser.parse_args()
    run(args.method, args.stage, args.gpu_lock.resolve(), args.memory_placement)
