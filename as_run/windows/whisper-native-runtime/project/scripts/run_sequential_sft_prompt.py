"""Supervise the six independent stage fits and publish an evaluation-ready registry."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/sequential_sft_prompt_18781"
DATA=ROOT/"data/followup_18781"
PY=ROOT/".pilot-venv/bin/python"
LOCK=Path("/tmp/whisper_18781_gpu.lock")
METHODS=("prompt","sft")
MIN_FREE_MIB={"prompt":5400,"sft":7300}


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path,item):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def event(name,**details):
    item={"utc":datetime.now(timezone.utc).isoformat(),"event":name,**details}
    with (OUT/"events.jsonl").open("a") as stream:
        stream.write(json.dumps(item)+"\n")
    print(item,flush=True)


def freeze():
    code=("fit_sequential_sft_prompt.py","run_sequential_sft_prompt.py","freeze_sequential_sft_prompt_order.py","train_full.py","train_soft_prompt.py","soft_prompt.py","training_checkpoint.py","eval_whisper.py")
    spec={"seed":18781,"groups":[["Arabic","Hindi"],["Korean","Mandarin"],["Spanish","Vietnamese"]],
          "model":"models/whisper-small","stages":[1,2,3],"batch_size":16,"epochs_per_stage":3,
          "microbatch":{"sft":1,"prompt":4},"lr":{"sft":1e-5,"prompt":1e-3},
          "conditions":"Use native 20-token seed initialization when training a prompt from bare Whisper. After each stage carry forward only the exact deployed weights. Reinitialize the optimizer and 50-update warmup/cosine-to-10% scheduler at every stage.",
          "selection":"Greedy 424 tokens, current-target validation only, batch 16 FP32 for both arms. Candidate zero is the actual incoming deployed model, bare Whisper at stage 1. Evaluate it and each of three epoch ends. Choose lowest corpus WER, ties resolve to earliest. Score using common FP16 batch32 evaluator separately.",
          "target_order":"Match the original sequential LoRA target DataLoader by stage: seed 18781+stage-1, batch 16, shuffle, four persistent workers, one generator across three iterations. The full index permutation is verified against a separate original drop_last=True run at every epoch. Both new arms retain the last partial batch per their pooled recipes. Order SHA256 is UTF-8 IDs, one LF after every ID.",
          "training":"FP32 token-weighted transcript/EOS loss; control tokens masked. No target or source replay. AdamW weight decay zero, max gradient norm 1. Full FT updates all parameters with nonreentrant gradient checkpointing. Prompt keeps backbone frozen in eval mode and updates only its 20 row embedding.",
          "code_sha256":{n:sha(ROOT/"scripts"/n) for n in code},
          "order_sha256":{f.name:sha(f) for f in [OUT/"expected_order_sha256.json",*(OUT/f"stage{i}_order_indices.json" for i in (1,2,3))]},
          "manifests_sha256":{f.name:sha(f) for f in sorted(DATA.glob("stage*_*.jsonl"))},
          "base_weights_sha256":sha(ROOT/"models/whisper-small/model.safetensors"),
          "gpu_min_free_mib_at_launch":MIN_FREE_MIB}
    path=OUT/"protocol.json"
    if path.exists() and read(path)!=spec:
        raise ValueError("Protocol changed. Existing stage fits require their frozen settings.")
    if not path.exists():write(path,spec)
    write(OUT/"stage0.json",{"method":"base","stage":0,"kind":"base","checkpoint":None,
                            "deployed_weights_sha256":spec["base_weights_sha256"],"best_step":0,"eval_checkpoint_args":[]})


def gpu_free_mib():
    output=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True,timeout=20)
    return int(output.splitlines()[0].strip())


def registry():
    deployed=[read(OUT/"stage0.json")]
    for method in METHODS:
        incoming=deployed[0]["deployed_weights_sha256"]
        for stage in (1,2,3):
            receipt=OUT/method/f"stage{stage}"/"deployment.json"
            if not receipt.exists():break
            data=read(receipt)
            if (data["method"],data["stage"],data["incoming_weights_sha256"])!=(method,stage,incoming):
                raise ValueError(f"Broken continuation at {receipt}")
            if data["checkpoint"]:
                weights=ROOT/data["checkpoint"]/("model.safetensors" if data["kind"]=="full" else "soft_prompt.safetensors")
                if sha(weights)!=data["deployed_weights_sha256"]:
                    raise ValueError(f"Corrupt checkpoint {weights}")
            elif data["deployed_weights_sha256"]!=deployed[0]["deployed_weights_sha256"]:
                raise ValueError("Inconsistent bare backbone fingerprint")
            incoming=data["deployed_weights_sha256"]
            deployed.append({k:data[k] for k in ("method","stage","kind","checkpoint","deployed_weights_sha256","best_epoch","best_step","eval_checkpoint_args")})
    write(OUT/"deployments.json",{"status":"complete" if len(deployed)==7 else "in_progress","deployed":deployed})


def launch(method,stage):
    dest=OUT/method/f"stage{stage}"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"deployment.json").is_file():return
    threshold=MIN_FREE_MIB[method]
    while True:
        event("waiting_for_gpu",method=method,stage=stage,min_free_mib=threshold)
        with LOCK.open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            # Release a cooperative lock during sustained competition with unrelated GPU users.
            free=gpu_free_mib()
            time.sleep(2)
            free=min(free,gpu_free_mib())
            if free<threshold:
                event("insufficient_free_vram",method=method,stage=stage,free_mib=free,min_mib=threshold)
            else:
                attempts=dest/"attempts"
                attempts.mkdir(exist_ok=True)
                attempt=attempts/f"{1+len(list(attempts.iterdir())):03d}"
                attempt.mkdir()
                env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","OMP_NUM_THREADS":"4","TOKENIZERS_PARALLELISM":"false","PYTHONUNBUFFERED":"1"}
                command=[str(PY),"-u","scripts/fit_sequential_sft_prompt.py",method,str(stage),str(attempt)]
                event("stage_fit_started",method=method,stage=stage,free_mib=free,attempt=str(attempt.relative_to(ROOT)))
                with (attempt/"run.log").open("w") as stream:
                    result=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode==0 and (dest/"deployment.json").is_file():
                    data=read(dest/"deployment.json")
                    event("stage_deployed",method=method,stage=stage,best_epoch=data["best_epoch"],kind=data["kind"],val_wer=data["best_val_wer"])
                    return
                if result.returncode!=75:
                    raise RuntimeError(f"Fit exited {result.returncode}, see {attempt/'run.log'}")
                threshold+=768
                event("retry_after_cuda_oom",method=method,stage=stage,required_free_mib=threshold)
        time.sleep(45)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/".fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze()
        registry()
        for stage in (1,2,3):
            for method in METHODS:
                launch(method,stage)
                registry()
        for stage in (1,2,3):
            receipts=[read(OUT/m/f"stage{stage}"/"deployment.json") for m in METHODS]
            if receipts[0]["order_hashes"]!=receipts[1]["order_hashes"]:
                raise ValueError(f"Target order mismatch between arms at stage {stage}")
        event("all_six_stage_fits_verified")


if __name__=="__main__":
    main()

