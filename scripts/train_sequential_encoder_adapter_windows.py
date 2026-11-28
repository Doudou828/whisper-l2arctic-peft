"""Train one continuation stage on Windows using frozen original-LoRA recording order."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sequential_encoder_adapter_18781"
ORDER = ROOT / "runs/sequential_sft_prompt_18781"
GROUP = ROOT / "data/followup_18781"
SEED = 18781
NATIVE_NAME = "l2_arctic_adapter"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def ids_sha(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def encoder_or_decoder_hash(model,side):
    h = hashlib.sha256()
    tensors = [(n,p) for n,p in sorted(model.named_parameters()) if f".{side}." in n and ".adapters." in n]
    assert len(tensors)==48
    for n,p in tensors:
        h.update(n.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check(stage, require_audio):
    key=f"stage{stage}"
    original=read(OUT/"frozen_protocol.json")
    assert sha(ROOT/"models/whisper-small/model.safetensors")==original["base_weights_sha256"]
    assert sha(ROOT/"scripts/train_adapter.py")==original["native_trainer_sha256"]
    assert sha(ROOT/"scripts/adapter_model.py")==original["native_model_sha256"]
    part=read(GROUP/"protocol.json")
    assert sha(GROUP/"protocol.json")==original["partitions_sha256"]
    data={}
    for split in ("train","val"):
        path=GROUP/f"{key}_{split}.jsonl"
        assert sha(path)==part["manifests"][f"{key}_{split}"]["manifest_sha256"]
        rows=[json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows)==part["manifests"][f"{key}_{split}"]["count"]
        if require_audio:
            missing=[r["id"] for r in rows if not (ROOT/r["audio"]).is_file()]
            if missing:raise FileNotFoundError(f"{len(missing)} unstaged {split} recordings; first {missing[:3]}")
        data[split]=rows
    order=read(ORDER/f"{key}_order_indices.json")
    if isinstance(order,dict):
        order=order.get("epochs",order.get("indices",order))
        if isinstance(order,dict):
            order=[order[str(i)] for i in range(1,4)]
    if len(order)!=3:raise ValueError("Expected three epoch orders")
    wanted=read(ORDER/"expected_order_sha256.json")[key]
    own=read(OUT/"expected_lora_order_sha256.json")[key]
    assert own==wanted
    rows=data["train"]
    for idx,receipt in zip(order,wanted):
        assert sorted(idx)==list(range(len(rows)))
        assert ids_sha([rows[i]["id"] for i in idx])==receipt["full"]
        assert ids_sha([rows[i]["id"] for i in idx[:len(rows)//16*16]])==receipt["drop_last_prefix"]
    prev=read(OUT/f"stage{stage-1}/deployment.json")
    assert prev["stage"]==stage-1 and prev["kind"]=="adapter"
    source=ROOT/prev["checkpoint"]
    for name,digest in prev["selected_checkpoint_hashes"].items():
        assert sha(source/name)==digest,(name,source)
    return data,order,wanted,prev


@contextmanager
def lock_stage(folder):
    import msvcrt
    path=folder/"windows_worker.lock"
    with path.open("a+b") as fd:
        if fd.tell()==0:fd.write(b"0");fd.flush()
        fd.seek(0)
        msvcrt.locking(fd.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            fd.seek(0)
            msvcrt.locking(fd.fileno(),msvcrt.LK_UNLCK,1)


def train(args):
    import adapters
    import numpy as np
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    import train_adapter
    from asr_common import make_normalizer
    from adapter_model import (load_whisper_with_adapter,save_adapter_checkpoint,_freeze_decoder_adapters,
                               assert_adapter_only_trainable,assert_no_trainable_decoder_adapters)
    data,order,wanted,prev=check(args.stage,True)
    rows=data["train"];val=data["val"]
    folder=OUT/f"stage{args.stage}";folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"deployment.json"
    with lock_stage(folder):
        if dest.is_file():
            j=read(dest)
            assert all(sha(ROOT/j["checkpoint"]/n)==d for n,d in j["selected_checkpoint_hashes"].items())
            print("Already deployed",j["checkpoint"]);return
        if not torch.cuda.is_available():raise RuntimeError("Windows CUDA runtime missing")
        torch.set_num_threads(2)
        torch.cuda.set_per_process_memory_fraction(args.memory_cap_mib*2**20/torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
        platform=dict(platform=sys.platform,python=sys.version,torch=torch.__version__,
                      cuda=torch.version.cuda,transformers=transformers.__version__,adapters=adapters.__version__,
                      implementation_sha256=sha(Path(__file__)))
        if adapters.__version__!="1.3.0" or transformers.__version__!="4.57.6":
            raise RuntimeError("Expected AdapterHub 1.3.0 and Transformers 4.57.6")
        source=ROOT/prev["checkpoint"]
        p,m,n=load_whisper_with_adapter(str(ROOT/"models/whisper-small"),source,dtype=torch.float32)
        assert n==NATIVE_NAME
        m.train_adapter(n);m.set_active_adapters(n);_freeze_decoder_adapters(m)
        assert_adapter_only_trainable(m,n);assert_no_trainable_decoder_adapters(m)
        initial_e,initial_d=encoder_or_decoder_hash(m,"encoder"),encoder_or_decoder_hash(m,"decoder")
        assert initial_e==prev["deployed_encoder_sha256"] and initial_d==prev["deployed_frozen_decoder_sha256"]
        m.config.use_cache=False
        m.cuda()
        params=[p for p in m.parameters() if p.requires_grad]
        assert len(params)==48 and sum(p.numel() for p in params)==1189632
        # CUDA IPC shared-memory cleanup does not apply with single-process Windows decoding.
        def clean():
            gc.collect();torch.cuda.empty_cache()
        train_adapter._cuda_cleanup=clean
        norm=make_normalizer(p.tokenizer)
        def dual_score(step,epoch):
            clean()
            scores={}
            for batch in sorted({4,8,args.comparison_batch}):
                scores[str(batch)]=train_adapter.evaluate(m,p,norm,val,batch,0)[0]
            print(f"stage={args.stage} epoch={epoch} update={step} WER {scores}",flush=True)
            return dict(step=step,epoch=epoch,val_wer=scores["4"],by_batch=scores)
        trainset=train_adapter.TrainSet(rows)
        native_collate=train_adapter.make_train_collate(p,m.config.decoder_start_token_id)
        def collate(ids):
            features,labels=native_collate([trainset[i] for i in ids])
            return features,labels,[rows[i]["id"] for i in ids]
        steps_per_epoch=len(rows)//16
        steps=3*steps_per_epoch
        warmup=max(1,int(.05*steps))
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01)
        schedule=get_linear_schedule_with_warmup(opt,warmup,steps)
        started=utc();clock=time.monotonic()
        ev=[dual_score(0,0)];best_wer=ev[0]["val_wer"];best_step=0;best_path=source
        best_enc=initial_e;receipts=[];updates=0;optimization_seconds=0.
        for epoch,indices in enumerate(order,1):
            observed=[];m.train()
            # Explicit saved indices preserve the Linux trace. Windows workers are unnecessary.
            loader=DataLoader(range(len(rows)),batch_size=16,sampler=indices,drop_last=True,num_workers=0,collate_fn=collate)
            for x,y,ids in loader:
                t=time.monotonic();opt.zero_grad(set_to_none=True);den=int(y.ne(-100).sum())
                for start in range(0,16,args.microbatch):
                    labels=y[start:start+args.microbatch]
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss=m(input_features=x[start:start+args.microbatch].cuda(),labels=labels.cuda()).loss
                    if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss")
                    (loss*(int(labels.ne(-100).sum())/den)).backward()
                torch.nn.utils.clip_grad_norm_(params,1.)
                opt.step();schedule.step();torch.cuda.synchronize()
                optimization_seconds+=time.monotonic()-t;updates+=1;observed.extend(ids)
                if updates % 50 == 0:
                    print(f"stage={args.stage} epoch={epoch} update={updates}/{steps} loss={float(loss.detach()):.4f}",flush=True)
            observed_sha=ids_sha(observed)
            assert observed_sha==wanted[epoch-1]["drop_last_prefix"]
            receipts.append(dict(epoch=epoch,observed_order_sha256=observed_sha,
                                 full_order_sha256=wanted[epoch-1]["full"],drop_last_count=len(rows)-len(observed)))
            ev.append(dual_score(updates,epoch))
            assert encoder_or_decoder_hash(m,"decoder")==initial_d
            if ev[-1]["val_wer"]<best_wer:
                best_step=updates;best_wer=ev[-1]["val_wer"];best_path=folder/f"epoch{epoch}"
                save_adapter_checkpoint(m,best_path,n,dict(placement="encoder",bottleneck_dim=64,reduction_factor=12,
                                             non_linearity="gelu",base_model="models/whisper-small",stage=args.stage,epoch=epoch))
                best_enc=encoder_or_decoder_hash(m,"encoder")
            write(folder/"windows_progress.json",dict(validation=ev,target_order=receipts))
        assert updates==steps
        selected={str(b):min(ev,key=lambda row:row["by_batch"][str(b)])["step"] for b in (4,8,args.comparison_batch)}
        assert selected["4"]==best_step
        if best_step==0:
            selected_files=prev["selected_checkpoint_hashes"]
        else:
            selected_files={n:sha(best_path/n) for n in prev["selected_checkpoint_hashes"]}
        _,verify_model,verify_name=load_whisper_with_adapter(str(ROOT/"models/whisper-small"),best_path,dtype=torch.float32)
        assert verify_name==n and encoder_or_decoder_hash(verify_model,"encoder")==best_enc
        assert encoder_or_decoder_hash(verify_model,"decoder")==initial_d
        del verify_model
        rec=dict(method="adapter",stage=args.stage,kind="adapter",checkpoint=best_path.relative_to(ROOT).as_posix(),
                 best_step=best_step,best_target_val_wer=best_wer,incoming_stage=prev["stage"],incoming_kind=prev["kind"],
                 incoming_checkpoint=prev["checkpoint"],incoming_target_val_wer=ev[0]["val_wer"],validation=ev,
                 validation_batch=4,validation_batch_check=dict(group_rows=len(val),best_step_by_batch=selected,
                 same_selection=len(set(selected.values()))==1),target_order=receipts,physical_batch=args.microbatch,effective_batch=16,
                 updates=updates,target_presentations=updates*16,train_rows=len(rows),validation_rows=len(val),
                 initial_encoder_sha256=initial_e,initial_frozen_decoder_sha256=initial_d,deployed_encoder_sha256=best_enc,
                 deployed_frozen_decoder_sha256=initial_d,selected_checkpoint_hashes=selected_files,
                 trainable_params=1189632,warmup_updates=warmup,optimizer="fresh per stage AdamW",serialization="direct immutable checkpoint path",
                 started_at_utc=started,completed_at_utc=utc(),wall_seconds=time.monotonic()-clock,
                 optimization_seconds=optimization_seconds,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 memory_cap_mib=args.memory_cap_mib,gpu_name=torch.cuda.get_device_name(0),environment=platform)
        write(dest,rec)
        print("Published",dest,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage",required=True,type=int,choices=(2,3))
    ap.add_argument("--check",action="store_true",help="CPU-only file, order and inheritance checks")
    ap.add_argument("--microbatch",type=int,choices=(1,2,4,8,16),default=16)
    ap.add_argument("--comparison-batch",type=int,choices=(8,16,32),default=32)
    ap.add_argument("--memory-cap-mib",type=int,default=10240)
    ap.add_argument("--gpu-lock",type=Path,default=ROOT/"runs/sequential-method-ranking-18781/.gpu.lock")
    a=ap.parse_args()
    if a.check:
        check(a.stage,True);print(f"Stage {a.stage} input/checkpoint checks passed",flush=True)
    else:
        from filelock import FileLock
        a.gpu_lock.parent.mkdir(parents=True,exist_ok=True)
        shared=FileLock(str(a.gpu_lock))
        print(f"Stage {a.stage} waiting for shared Windows GPU lock",flush=True)
        with shared:
            print(f"Stage {a.stage} acquired shared Windows GPU lock",flush=True)
            train(a)

