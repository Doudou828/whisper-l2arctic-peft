"""Frozen sequential accent and pooled CSSVD experiments for CMU 18-781."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.asr_common import make_normalizer, read_manifest, patch_peft_torchao
from scripts.attention_gates import PROJECTION_PATH
from scripts.model_snapshot import model_files
from scripts.train_lora import TrainSet, make_train_collate, evaluate

OUT = ROOT / "runs/proposal-sequence-18781"
BASE = ROOT / "models/whisper-small"
GROUP_DATA = ROOT / "data/followup_18781"
SEED = 18781


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


class TailRotation(nn.Module):
    """Learn a first-order Cayley rotation in the smallest 40% singular directions."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        matrix = base.weight.detach().float()
        k = math.floor(0.4 * min(matrix.shape))
        # CPU fp32 SVD avoids poor conditioning from approximate CUDA SVD drivers.
        u, singular, vh = torch.linalg.svd(matrix.cpu(), full_matrices=False)
        self.register_buffer("left", (u[:, -k:] * singular[-k:]).contiguous().to(matrix.device))
        self.register_buffer("right", vh[-k:].contiguous().to(matrix.device))
        self.register_buffer("upper", torch.triu_indices(k, k, offset=1, device=matrix.device))
        self.coefficients = nn.Parameter(torch.empty(k * (k - 1) // 2, device=matrix.device))
        nn.init.normal_(self.coefficients, std=1e-4)
        self.k = k

    def delta(self):
        with torch.autocast(device_type=self.base.weight.device.type, enabled=False):
            upper = self.upper
            skew_upper = self.coefficients.new_zeros((self.k, self.k)).index_put(
                (upper[0], upper[1]), self.coefficients)
            # Original W already contains U_tail S_tail I V_tail^T. Add G-I.
            change = -2 * (skew_upper - skew_upper.T)
            return (self.left @ change) @ self.right

    def forward(self, inputs):
        return F.linear(inputs, self.base.weight + self.delta(), self.base.bias)


def projections(model):
    return [(name, mod) for name, mod in model.named_modules() if PROJECTION_PATH.search(name)]


def replace(model, name, module):
    parent, attr = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), attr, module)


def wrap(model, method):
    model.requires_grad_(False)
    layers = projections(model)
    assert len(layers) == 144 and all(isinstance(layer, nn.Linear) for _, layer in layers)
    if method == "cssvd":
        for name, layer in layers:
            replace(model, name, TailRotation(layer))
        return model
    patch_peft_torchao()
    from peft import LoraConfig, get_peft_model
    config = LoraConfig(r=32, lora_alpha=64, lora_dropout=.05,
                        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], bias="none")
    return get_peft_model(model, config)


@contextmanager
def evaluation_model(model, method, scale):
    """Temporarily materialize each projection for inexpensive token-by-token generation."""
    model.eval()
    trunk = model if method == "cssvd" else model.get_base_model()
    saved = []
    try:
        with torch.no_grad():
            # Enumerate before replacing modules in-place.
            for name, layer in list(projections(trunk)):
                base = layer.base if method == "cssvd" else layer.get_base_layer()
                delta = layer.delta() if method == "cssvd" else layer.get_delta_weight("default")
                merged = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                                   device="meta", dtype=base.weight.dtype)
                merged.weight = nn.Parameter(base.weight.detach() + scale * delta, requires_grad=False)
                if base.bias is not None:
                    merged.bias = base.bias
                saved.append((name, layer))
                replace(trunk, name, merged)
            yield trunk
    finally:
        for name, layer in saved:
            replace(trunk, name, layer)
        model.train()


def trainable_state(model):
    return {k: v.detach().cpu().contiguous() for k, v in model.named_parameters() if v.requires_grad}


def restore_trainable(model, state):
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    assert set(state) == set(params)
    with torch.no_grad():
        for k, v in params.items():
            v.copy_(state[k])


def settings(stage, method):
    if stage == 0:
        train, val = ROOT/"data/manifest_train_dual.jsonl", ROOT/"data/manifest_val_dual.jsonl"
        parent = BASE
    else:
        train, val = [GROUP_DATA/f"stage{stage}_{split}.jsonl" for split in ("train", "val")]
        parent = BASE if stage == 1 else OUT/method/f"stage{stage-1}"/"merged"
    # FTA includes the pretrained model in the running weight average. CSSVD protects
    # the base via the fixed head and averages the acquired tasks starting at task 2.
    scale = 1.0 if method in ("lora","replay") else 1.0/(stage+1) if method == "fta" else 1.0/max(1,stage)
    folder = OUT/method/("pooled" if stage == 0 else f"stage{stage}")
    return train, val, parent, scale, folder


def replay_buffer(stage):
    """Quota-stratified bounded memory. Stable priorities retain nested prefixes."""
    pools = [("ls", read_manifest("ls_replay"))]
    for previous in range(1,stage):
        pools.append((f"stage{previous}",read_manifest(str(GROUP_DATA/f"stage{previous}_train.jsonl"))))
    result=[]
    for i,(origin,rows) in enumerate(pools):
        limit=1000//len(pools) + (i < 1000 % len(pools))
        def priority(row):
            return hashlib.sha256(f"{SEED}|{origin}|{row['id']}".encode()).digest()
        result.extend(dict(row,replay_origin=origin) for row in sorted(rows,key=priority)[:limit])
    assert len(result)==len({r["id"] for r in result})==1000
    assert all(0 < r["duration"] <= 30 for r in result)
    return result


def run(stage, method):
    train, val, parent, scale, folder = settings(stage, method)
    folder.mkdir(parents=True, exist_ok=True)
    train_rows = read_manifest(str(train))
    val_rows = read_manifest(str(val))
    count = len(train_rows)//16
    total = 3*count
    seed = SEED if not stage else SEED + stage - 1
    base_hashes = {p.relative_to(BASE).as_posix():sha(p) for p in model_files(BASE)}
    spec = dict(method=method, stage=stage, seed=seed, train_sha256=sha(train), val_sha256=sha(val),
                base_sha256=base_hashes, input_weights_sha256=sha(parent/"model.safetensors"),
                epochs=3, max_updates=total, batch=16, learning_rate=2e-5, warmup=100,
                avg_scale=scale, train_size=len(train_rows), val_size=len(val_rows),
                attention_projections=144, matched_specaugment=True, train_precision="bf16-autocast",
                checkpoint_rule="lowest current-stage raw validation WER, including incoming model; ties keep earlier",
                source_gradient_examples_per_update="4 from mixed bounded memory" if method=="replay" else 0, eval_every="100 updates and last" if stage==0 else "epoch end",
                code_sha256=sha(Path(__file__)))
    specfile = folder/"protocol.json"
    if specfile.exists() and json.loads(specfile.read_text()) != spec:
        raise ValueError(f"Stage protocol changed: {folder}")
    write_json(specfile, spec)
    summary = folder/"train_summary.json"
    if summary.exists():
        result=json.loads(summary.read_text())
        if sha(folder/"merged/model.safetensors")!=result["merged_sha256"]: raise ValueError("Stage checkpoint checksum mismatch")
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    print(f"Starting {method} stage {stage} ({len(train_rows)} train / {len(val_rows)} val)",flush=True)
    start = time.monotonic()
    processor = WhisperProcessor.from_pretrained(str(BASE),local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    plain = WhisperForConditionalGeneration.from_pretrained(str(parent),local_files_only=True)
    plain.config.use_cache=False
    plain.config.apply_spec_augment=True
    plain.config.mask_time_prob=.05; plain.config.mask_time_length=10
    plain.config.mask_feature_prob=.05; plain.config.mask_feature_length=10
    sot=plain.config.decoder_start_token_id
    model=wrap(plain,method).to("cuda")
    trainables=[v for v in model.parameters() if v.requires_grad]
    nparams=sum(v.numel() for v in trainables)
    assert nparams==(144*307*306//2 if method=="cssvd" else 7077888)
    # Equalize example order and stochastic augmentation seed across arm initializations.
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    loader=DataLoader(TrainSet(train_rows),batch_size=16,shuffle=True,drop_last=True,
          num_workers=4,persistent_workers=True,generator=torch.Generator().manual_seed(seed),
          collate_fn=make_train_collate(processor,sot))
    normalize=make_normalizer(processor.tokenizer)
    replay_rows=replay_buffer(stage) if method=="replay" else []
    replay_order=[]
    if replay_rows:
        from scripts.asr_common import load_audio
        if {r["id"] for r in replay_rows} & {r["id"] for r in train_rows}: raise ValueError("Current targets in past memory")
        replay_rng=np.random.default_rng(seed+100000)
        replay_collate=make_train_collate(processor,sot)
        with (folder/"replay_buffer.jsonl").open("w") as f:
            for row in replay_rows:f.write(json.dumps(row)+"\n")
        replay_pool_ids=[]
    optim=torch.optim.AdamW(trainables,lr=2e-5,weight_decay=.01)
    schedule=get_linear_schedule_with_warmup(optim,100,total)
    def score(scale):
        with evaluation_model(model,method,scale) as merged:
            return float(evaluate(merged,processor,normalize,val_rows,32,4)[0])
    torch.cuda.reset_peak_memory_stats()
    shared = method == "fta" and stage == 1
    if shared:
        # Both LoRA arms train from the identical base for the first accent pair.
        import shutil
        source = OUT/"lora"/"stage1"
        previous = json.loads((source/"train_summary.json").read_text())
        trace = json.loads((source/"protocol.json").read_text())
        for k in ("train_sha256", "val_sha256", "input_weights_sha256", "seed", "max_updates", "code_sha256"):
            assert trace[k] == spec[k]
        best = previous["best_unaveraged_val_wer"]
        best_step = previous["best_step"]
        step = previous["updates"]
        history = previous["epoch_evaluations"]
        train_seconds = 0.
        shutil.copyfile(source/"best.safetensors", folder/"best.safetensors")
        write_json(folder/"validation.json",history)
    else:
        best=score(0); best_step=0; history=[dict(step=0,val_wer=best)]
        save_file(trainable_state(model),str(folder/"best.safetensors"))
        step=0; train_seconds=0.; stale=0
        for epoch in range(3):
            model.train()
            for features,labels in loader:
                t=time.monotonic()
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=model(input_features=features.cuda(),labels=labels.cuda()).loss
                if replay_rows:
                    if len(replay_pool_ids)<4:
                        replay_pool_ids.extend(replay_rng.permutation(len(replay_rows)).tolist())
                    ids=replay_pool_ids[:4];del replay_pool_ids[:4]
                    replay_order.extend(ids)
                    source_features,source_labels=replay_collate([(load_audio(replay_rows[j]["audio"]),replay_rows[j]["text"]) for j in ids])
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        source_loss=model(input_features=source_features.cuda(),labels=source_labels.cuda()).loss
                        loss=.8*loss + .2*source_loss
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainables,1.0)
                optim.step();schedule.step();step+=1
                torch.cuda.synchronize()
                train_seconds+=time.monotonic()-t
                if step%100==0:
                    print(f"{method} stage={stage} step={step}/{total} loss={float(loss.detach()):.4f}",flush=True)
                check=(step%100==0 or step==total) if stage==0 else step%count==0
                if check:
                    value=score(1)
                    history.append(dict(step=step,val_wer=value))
                    if value<best:
                        best,best_step,stale=value,step,0
                        tmp=folder/"best.pending.safetensors"
                        save_file(trainable_state(model),str(tmp));tmp.replace(folder/"best.safetensors")
                    else:
                        stale+=1
                    write_json(folder/"validation.json",history)
                    print("validation",method,stage,step,value,"best",best_step,flush=True)
                if stage==0 and stale>=6:
                    break
            if stage==0 and stale>=6:
                break
    restore_trainable(model,load_file(str(folder/"best.safetensors")))
    # The exact incoming model is the step-zero candidate even for nonzero CSSVD init.
    deployed_scale=scale if best_step else 0.
    with evaluation_model(model,method,deployed_scale) as merged:
        merged.config.use_cache=True
        merged.config.apply_spec_augment=False
        path=folder/"merged"
        path.mkdir(exist_ok=True)
        merged.save_pretrained(path,safe_serialization=True)
        write_json(path/"full_tuning_config.json",{"base_model_sha256":base_hashes,
                   "global_step":best_step,"method":method,"stage":stage,"merged_update_scale":deployed_scale})
    result=dict(shared_first_fit=shared,method=method,stage=stage,trainable_params=nparams,updates=step,best_step=best_step,
          best_unaveraged_val_wer=best,previous_val_wer=history[0]["val_wer"],scale=deployed_scale,
          train_gpu_step_sec=train_seconds,wall_sec=time.monotonic()-start,
          peak_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
          compact_trainable_bytes=(folder/"best.safetensors").stat().st_size,
          merged_sha256=sha(folder/"merged/model.safetensors"),epoch_evaluations=history)
    if replay_rows:
        from collections import Counter
        result["replay"]={"buffer_size":len(replay_rows),"total_draws":len(replay_order),
            "unique_audio_hours":sum(replay_rows[j]["duration"] for j in set(replay_order))/3600,
            "draws_by_origin":dict(Counter(replay_rows[j]["replay_origin"] for j in replay_order)),
            "buffer_by_origin":dict(Counter(r["replay_origin"] for r in replay_rows)),
            "draw_order_sha256":hashlib.sha256("\n".join(replay_rows[j]["id"] for j in replay_order).encode()).hexdigest()}
    write_json(summary,result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method",choices=["lora","fta","cssvd","replay"],required=True)
    ap.add_argument("--stage",type=int,choices=range(4),required=True)
    args=ap.parse_args()
    run(args.stage,args.method)
