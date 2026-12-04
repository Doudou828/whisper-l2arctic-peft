"""Train the published Whisper encoder SeqBn recipe on three successive accent pairs."""
import argparse
from contextlib import contextmanager
import datetime
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from adapter_model import (_freeze_decoder_adapters, assert_adapter_only_trainable,
                           assert_no_trainable_decoder_adapters, build_whisper_with_adapter,
                           load_whisper_with_adapter, save_adapter_checkpoint)
from asr_common import make_normalizer, read_manifest
from train_adapter import TrainSet, evaluate, make_train_collate

BASE = ROOT / "models/whisper-small"
GROUPS = ROOT / "data/followup_18781"
OUT = ROOT / "runs/sequential_encoder_adapter_18781"
SEED = 18781
NAME = "l2_arctic_adapter"
EPOCHS = 3
BATCH = 16
VAL_BATCH = 32
SMI = "/usr/lib/wsl/lib/nvidia-smi"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text())


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def ids_digest(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def parameter_digest(model, side):
    stream = hashlib.sha256()
    found = []
    for name, tensor in sorted(model.named_parameters()):
        if f".{side}." in name and ".adapters." in name:
            found.append(name)
            stream.update(name.encode())
            stream.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    assert len(found) == 48
    return stream.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def group_data(stage):
    protocol = load_json(GROUPS / "protocol.json")
    result = []
    for part in ["train", "val"]:
        key = f"stage{stage}_{part}"
        path = GROUPS / (key + ".jsonl")
        rows = read_manifest(str(path))
        assert digest(path) == protocol["manifests"][key]["manifest_sha256"]
        assert len(rows) == protocol["manifests"][key]["count"]
        assert set(r["accent"] for r in rows) == set(protocol["stage_accents"][str(stage)])
        result.append(rows)
    return result


def original_epoch_orders(rows, stage):
    """Recover the original sequential LoRA sampler trace, including DataLoader RNG draws."""
    def streamed(drop_last):
        loader = DataLoader(range(len(rows)),batch_size=BATCH,shuffle=True,drop_last=drop_last,
                            num_workers=4,persistent_workers=True,
                            generator=torch.Generator().manual_seed(SEED+stage-1))
        return [[i for batch in loader for i in batch.tolist()] for epoch in range(EPOCHS)]
    full = streamed(False)
    clipped = streamed(True)
    kept = len(rows)//BATCH*BATCH
    assert all(len(a)==len(rows) and a[:kept]==b for a,b in zip(full,clipped))
    return full


def protocol():
    return dict(method="adapter", seed=SEED, backend="AdapterHub SeqBnConfig", encoder_trainable=1189632,
                decoder_adapter_trainability="frozen and carried", width=64, non_linearity="gelu",
                effective_batch=BATCH, epochs=EPOCHS, learning_rate=1e-4, weight_decay=.01, warmup_ratio=.05,
                optimizer="AdamW reset each stage, linear warmup/decay, global grad clip 1",
                input_order="Original sequential LoRA trace: persistent 4-worker shuffled DataLoader over canonical stage manifest, dedicated generator seeded 18781+stage-1; validate retained prefixes against an independent drop_last=True loader",
                precision="FP32 master weights, BF16 autocast training and validation, native 32-recording greedy validation",
                checkpoint_selection="Bare base incoming for stage 1. Later incoming is the selected previous deployment. Minimize current-stage full validation corpus WER among incoming and three epoch-end models. Strict improvement; earliest wins ties. Initial adapter scores are diagnostic.",
                microbatch_policy="16 if at least 10240 MiB free, otherwise 8 if at least 7680 MiB free. CE weighted by nonpadding tokens per slice; 16 target recordings per update. Reserve at least 1536 MiB.",
                base_weights_sha256=digest(BASE/"model.safetensors"),
                partitions_sha256=digest(GROUPS/"protocol.json"),
                native_trainer_sha256=digest(ROOT/"scripts/train_adapter.py"),
                native_model_sha256=digest(ROOT/"scripts/adapter_model.py"),
                implementation_sha256=digest(Path(__file__)))


class IndexedTrainSet(TrainSet):
    def __getitem__(self, idx):
        audio, text = super().__getitem__(idx)
        return audio, text, self.items[idx]["id"]


def indices_and_features(processor, sot):
    native_collator = make_train_collate(processor, sot)
    def collate(samples):
        feats, labels = native_collator([(audio,text) for audio,text,_ in samples])
        return feats, labels, [sid for _,_,sid in samples]
    return collate


def release():
    gc.collect()
    torch.cuda.empty_cache()


def val_score(model, processor, rows):
    return evaluate(model, processor, make_normalizer(processor.tokenizer), rows, VAL_BATCH, 4)[0]


def lock_checkpoint(folder, best):
    link = folder / "best"
    temporary = folder / ".selected-adapter.tmp"
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(os.path.relpath(best, folder), target_is_directory=True)
    temporary.replace(link)


def select_input(stage):
    if stage == 1:
        return {"kind":"base", "checkpoint":relative(BASE), "stage":0}
    parent = load_json(OUT / f"stage{stage-1}/deployment.json")
    assert parent["stage"] == stage - 1
    return parent


def fit(stage, microbatch, memory_cap_mib):
    import adapters
    import transformers
    folder = OUT / f"stage{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    total_mem = torch.cuda.get_device_properties(0).total_memory
    fraction = min(1., memory_cap_mib*(2**20)/total_mem)
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.cuda.reset_peak_memory_stats()
    train, val = group_data(stage)
    incoming = select_input(stage)
    started = now()
    start_clock = time.monotonic()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    if incoming["kind"] == "base":
        processor = WhisperProcessor.from_pretrained(str(BASE),local_files_only=True)
        processor.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
        plain = WhisperForConditionalGeneration.from_pretrained(str(BASE),local_files_only=True).to("cuda")
        incoming_wer = val_score(plain,processor,val)
        del plain
        release()
        # Match the published seed initialization, independent of the bare-base validation.
        torch.manual_seed(SEED)
        model,processor,_ = build_whisper_with_adapter(str(BASE),NAME,64,non_linearity="gelu",placement="encoder")
        model.cuda()
        initialized_wer = val_score(model,processor,val)
    else:
        processor,model,name = load_whisper_with_adapter(str(BASE),ROOT/incoming["checkpoint"],dtype=torch.float32)
        assert name == NAME
        model.train_adapter(name)
        model.set_active_adapters(name)
        _freeze_decoder_adapters(model)
        model.cuda()
        assert parameter_digest(model,"encoder") == incoming["deployed_encoder_sha256"]
        assert parameter_digest(model,"decoder") == incoming["deployed_frozen_decoder_sha256"]
        incoming_wer = val_score(model,processor,val)
        initialized_wer = None
    model.config.use_cache=False
    assert_adapter_only_trainable(model,NAME)
    assert_no_trainable_decoder_adapters(model)
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params)==48 and sum(p.numel() for p in params)==1189632
    assert all(".encoder." in n and ".adapters." in n for n,p in model.named_parameters() if p.requires_grad)
    init_enc, init_dec = parameter_digest(model,"encoder"), parameter_digest(model,"decoder")
    steps_per_epoch = len(train)//BATCH
    total_updates = steps_per_epoch * EPOCHS
    warmup = max(1, int(.05 * total_updates))
    optimizer = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
    schedule = get_linear_schedule_with_warmup(optimizer,warmup,total_updates)
    best_wer,best_step,best_path,best_kind = incoming_wer,0,ROOT/incoming["checkpoint"],incoming["kind"]
    best_enc = incoming.get("deployed_encoder_sha256")
    best_dec = incoming.get("deployed_frozen_decoder_sha256")
    scores = [{"step":0,"epoch":0,"val_wer":incoming_wer,"kind":incoming["kind"]}]
    print(f"Stage {stage}: incoming={incoming['kind']}, val WER={incoming_wer:.4f}%, diagnostic init={initialized_wer}, token-weighted physical/effective batch={microbatch}/{BATCH}",flush=True)
    hashes = []
    updates,presentations,optimization_seconds = 0,0,0.
    target_dataset = IndexedTrainSet(train)
    collate = indices_and_features(processor,model.config.decoder_start_token_id)
    all_orders = original_epoch_orders(train, stage)
    for epoch, order in enumerate(all_orders):
        model.train()
        loader = DataLoader(target_dataset,batch_size=BATCH,sampler=order,drop_last=True,
                            collate_fn=collate,num_workers=4)
        observed = []
        for feats, labels, ids in loader:
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            tokens = int(labels.ne(-100).sum())
            for k in range(0,BATCH,microbatch):
                y = labels[k:k+microbatch]
                scale = int(y.ne(-100).sum())/tokens
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss = model(input_features=feats[k:k+microbatch].cuda(),labels=y.cuda()).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss, stage {stage}, update {updates}")
                (loss*scale).backward()
            torch.nn.utils.clip_grad_norm_(params,1.0)
            optimizer.step()
            schedule.step()
            torch.cuda.synchronize()
            optimization_seconds += time.monotonic()-start
            updates += 1
            presentations += len(ids)
            observed.extend(ids)
        expected = [train[i]["id"] for i in order[:steps_per_epoch*BATCH]]
        assert observed == expected
        hashes.append(dict(epoch=epoch+1,full_order_sha256=ids_digest([train[i]["id"] for i in order]),
                           observed_order_sha256=ids_digest(observed),drop_last_count=len(order)-len(observed)))
        current = val_score(model,processor,val)
        enc,dec = parameter_digest(model,"encoder"),parameter_digest(model,"decoder")
        assert dec==init_dec, "Frozen decoder changed"
        scores.append(dict(step=updates,epoch=epoch+1,val_wer=current))
        if current < best_wer:
            path = folder/f"epoch{epoch+1}"
            save_adapter_checkpoint(model,path,NAME,dict(placement="encoder",bottleneck_dim=64,
                reduction_factor=12,non_linearity="gelu",base_model=str(BASE),stage=stage,epoch=epoch+1))
            best_wer,best_step,best_kind,best_path,best_enc,best_dec = current,updates,"adapter",path,enc,dec
        print(f"Stage {stage}, epoch {epoch+1}, update {updates}: validation WER={current:.4f}%, selected {best_step}",flush=True)
        save_json(folder/"progress.json",dict(scores=scores,epoch_order=hashes,presentations=presentations))
    assert updates==total_updates and presentations==BATCH*updates
    checkpoint = relative(BASE)
    if best_kind=="adapter":
        lock_checkpoint(folder,best_path.resolve())
        checkpoint = relative(folder/"best")
        selected_files = {p.name:digest(p) for p in best_path.iterdir() if p.is_file()}
    else:
        selected_files = {"model.safetensors":digest(BASE/"model.safetensors")}
    meta = dict(method="adapter",stage=stage,checkpoint=checkpoint,kind=best_kind,best_step=best_step,
                best_target_val_wer=best_wer,incoming_stage=incoming["stage"],incoming_kind=incoming["kind"],
                incoming_checkpoint=incoming["checkpoint"],incoming_target_val_wer=incoming_wer,
                initialized_target_val_wer_diagnostic=initialized_wer,validation=scores,
                train_rows=len(train),validation_rows=len(val),trainable_params=1189632,
                effective_batch=BATCH,physical_batch=microbatch,validation_batch=VAL_BATCH,warmup_updates=warmup,
                updates=updates,target_presentations=presentations,target_order=hashes,
                initial_encoder_sha256=init_enc,initial_frozen_decoder_sha256=init_dec,
                deployed_encoder_sha256=best_enc,deployed_frozen_decoder_sha256=best_dec,
                selected_checkpoint_hashes=selected_files,
                gpu_name=torch.cuda.get_device_name(0),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                memory_cap_mib=memory_cap_mib,torch_version=torch.__version__,transformers=transformers.__version__,
                adapters=adapters.__version__,optimization_seconds=optimization_seconds,wall_seconds=time.monotonic()-start_clock,
                started_at_utc=started,completed_at_utc=now())
    save_json(folder/"deployment.json",meta)


@contextmanager
def private_lock():
    with (OUT/".supervisor.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def gpu_free():
    output = subprocess.check_output([SMI,"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return int(output.strip().splitlines()[0])


def supervise():
    OUT.mkdir(parents=True,exist_ok=True)
    spec = protocol()
    path = OUT/"frozen_protocol.json"
    with private_lock():
        if path.is_file() and load_json(path)!=spec:
            raise ValueError("Frozen protocol changed")
        save_json(path,spec)
        for stage in (1,2,3):
            deployed = OUT/f"stage{stage}/deployment.json"
            if deployed.exists():
                selected=load_json(deployed)
                assert all(digest(ROOT/selected["checkpoint"]/k)==v for k,v in selected["selected_checkpoint_hashes"].items())
                continue
            while True:
                print(f"Waiting for GPU lock, stage {stage}",flush=True)
                with open("/tmp/whisper_18781_gpu.lock","a") as gpu_lock:
                    fcntl.flock(gpu_lock,fcntl.LOCK_EX)
                    free = gpu_free()
                    if free>=7680:
                        physical = 16 if free>=10240 else 8
                        # Limit to the previous native peak plus runtime headroom (10 GiB),
                        # or to free memory less a separate external-process reserve.
                        cap=min(10240,free-1536)
                        print(f"Starting stage {stage} with {free} MiB free and allocator cap {cap} MiB",flush=True)
                        subprocess.run([sys.executable,"-u",str(Path(__file__)),"--stage",str(stage),
                                        "--microbatch",str(physical),"--memory-cap-mib",str(cap)],check=True)
                        break
                print(f"GPU has {free} MiB free; waiting for at least 7680 MiB",flush=True)
                time.sleep(45)
        print("All three stage deployments complete.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=int,choices=[1,2,3])
    parser.add_argument("--microbatch",type=int,choices=[8,16])
    parser.add_argument("--memory-cap-mib",type=int)
    args=parser.parse_args()
    if args.stage:
        fit(args.stage,args.microbatch,args.memory_cap_mib)
    else:
        supervise()

