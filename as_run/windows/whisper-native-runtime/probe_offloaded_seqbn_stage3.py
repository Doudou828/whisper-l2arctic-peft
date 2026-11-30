"""Probe full physical 16 with bit-preserving host storage under restricted native VRAM."""
from contextlib import nullcontext
import argparse
import json
from pathlib import Path
import sys
import time


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--cap",type=int,required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent
    sys.path[:0]=[str(here/"adapter-packages"),str(here/"project/scripts")]
    import torch
    import psutil
    import train_adapter
    import train_sequential_encoder_adapter_windows as target
    from adapter_model import load_whisper_with_adapter,_freeze_decoder_adapters
    from asr_common import make_normalizer
    from seqbn_saved_activations import offload_saved_activations
    from seqbn_generation_cache import offload_validation_cross_cache
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    train_adapter._cuda_cleanup=torch.cuda.empty_cache
    data,order,_,prev=target.check(3,True)
    p,m,n=load_whisper_with_adapter(str(target.ROOT/"models/whisper-small"),target.ROOT/prev["checkpoint"],dtype=torch.float32)
    m.train_adapter(n);m.set_active_adapters(n);_freeze_decoder_adapters(m);m.config.use_cache=False;m.cuda()
    before=target.encoder_or_decoder_hash(m,"encoder");assert before==prev["deployed_encoder_sha256"]
    params=[t for t in m.parameters() if t.requires_grad];assert sum(t.numel() for t in params)==1189632
    opt=torch.optim.AdamW(params,lr=0.,weight_decay=.01)
    trainset=train_adapter.TrainSet(data["train"]);collate=train_adapter.make_train_collate(p,m.config.decoder_start_token_id)
    longest=sorted(range(len(trainset)),key=lambda i:len(p.tokenizer(data["train"][i]["text"]).input_ids),reverse=True)
    physical=2 if args.cap<3500 else 4
    print(json.dumps(dict(probe="host activation offload",target_physical_batch=16,effective_batch=16,
                          calibration_physical_batch=physical,allocator_cap_mib=args.cap)),flush=True)
    def grads(indices,batch,offload):
        opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        x,y=collate([trainset[i] for i in indices]);den=int(y.ne(-100).sum());total=0.;t=time.monotonic()
        with offload_saved_activations(m) if offload else nullcontext() as traffic:
            for start in range(0,16,batch):
                labels=y[start:start+batch];weight=int(labels.ne(-100).sum())/den
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=m(input_features=x[start:start+batch].cuda(),labels=labels.cuda()).loss
                (loss*weight).backward();total+=float(loss.detach())*weight
        gradients=torch.cat([v.grad.detach().cpu().float().flatten() for v in params]);torch.cuda.synchronize()
        info=dict(loss=total,seconds=time.monotonic()-t,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,traffic=traffic)
        return info,gradients
    def diff(a,b):
        return dict(max_abs=float((a-b).abs().max()),relative_l2=float((a-b).norm()/a.norm()),cosine=float(torch.nn.functional.cosine_similarity(a,b,dim=0)))
    raw,a=grads(order[0][:16],physical,False);raw_repeat,b=grads(order[0][:16],physical,False)
    off,c=grads(order[0][:16],physical,True)
    print(json.dumps(dict(physical_reference=physical,native=raw,native_repeat=raw_repeat,offloaded=off,
                          native_control=diff(a,b),with_offloading=diff(a,c),compared_tensors=len(params))),flush=True)
    original,d=grads(order[0][:16],16,True)
    print(json.dumps(dict(physical16=original,physical16_vs_reference=diff(a,d))),flush=True)
    torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
    extreme,_=grads(longest[:16],16,True)
    torch.nn.utils.clip_grad_norm_(params,1.);opt.step();torch.cuda.synchronize()
    assert target.encoder_or_decoder_hash(m,"encoder")==before
    print(json.dumps(dict(full_16_adamw_verified=True,longest=extreme,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                          available_host_mib=psutil.virtual_memory().available/2**20)),flush=True)
    if args.cap>=2950:
        try:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            full_recompute,e=grads(order[0][:16],16,False)
            long_recompute,_=grads(longest[:16],16,False)
            torch.nn.utils.clip_grad_norm_(params,1.);opt.step();torch.cuda.synchronize()
            assert target.encoder_or_decoder_hash(m,"encoder")==before and full_recompute["loss"]==original["loss"]
            print(json.dumps(dict(full_16_recompute_adamw_verified=True,physical16_offload_vs_recompute=diff(d,e),
                                  first=full_recompute,longest=long_recompute,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)
        except torch.OutOfMemoryError as problem:
            print(json.dumps(dict(physical16_recompute_oom=str(problem))),flush=True)
            opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    norm=make_normalizer(p.tokenizer)
    short=data["val"][:32]
    _,native_hyps=train_adapter.evaluate(m,p,norm,short,8,0)
    with offload_validation_cross_cache(m,minimum_batch=8) as traffic:
        _,offload_hyps=train_adapter.evaluate(m,p,norm,short,8,0)
    mismatches=sum(a!=b for a,b in zip(native_hyps,offload_hyps))
    assert traffic["prefills"]==48 and traffic["restored_bytes"]>0 and mismatches==0
    print(json.dumps(dict(native_cached_vs_offloaded_batch8_raw_mismatches=mismatches,recordings=len(short),traffic=traffic)),flush=True)
    previous_val=[json.loads(s) for s in (target.GROUP/"stage2_val.jsonl").read_bytes().splitlines()]
    expected=next(r["by_batch"]["32"] for r in prev["validation"] if r["step"]==prev["best_step"])
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    with offload_validation_cross_cache(m) as traffic:
        measured,_=train_adapter.evaluate(m,p,norm,previous_val,32,0)
    assert traffic["prefills"]>0 and measured==expected
    print(json.dumps(dict(cache_calibration_wer=measured,original_batch32_wer=expected,calibration_rows=len(previous_val),traffic=traffic)),flush=True)
    with offload_validation_cross_cache(m) as traffic:
        _,_=train_adapter.evaluate(m,p,norm,data["val"],32,0)
    print(json.dumps(dict(validation_verified=True,batch=32,validation_rows=len(data["val"]),traffic=traffic,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)


if __name__=="__main__":main()
