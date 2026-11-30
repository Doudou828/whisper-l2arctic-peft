"""Measure stage-3 continuation memory with real examples and ephemeral optimizer state."""
import argparse
import json
from pathlib import Path
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--microbatch", type=int, required=True, choices=(1, 2, 4, 8, 16))
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--val-batch", type=int, required=True, choices=(4, 8, 32))
    ap.add_argument("--checkpoint-full-batch", action="store_true")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here / "adapter-packages"), str(here / "project/scripts")]
    import torch
    import train_adapter
    from adapter_model import load_whisper_with_adapter, _freeze_decoder_adapters
    from asr_common import make_normalizer
    import train_sequential_encoder_adapter_windows as target
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.cap * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    train_adapter._cuda_cleanup = torch.cuda.empty_cache
    data, order, _, previous = target.check(3, True)
    p, m, name = load_whisper_with_adapter(str(target.ROOT / "models/whisper-small"),
                                           target.ROOT / previous["checkpoint"], dtype=torch.float32)
    m.train_adapter(name); m.set_active_adapters(name); _freeze_decoder_adapters(m)
    m.config.use_cache = False
    m.cuda()
    params = [x for x in m.parameters() if x.requires_grad]
    assert sum(t.numel() for t in params) == 1189632
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01)
    trainset = train_adapter.TrainSet(data["train"])
    collate = train_adapter.make_train_collate(p, m.config.decoder_start_token_id)
    longest = sorted(range(len(trainset)), key=lambda i: len(p.tokenizer(data["train"][i]["text"]).input_ids), reverse=True)
    if args.checkpoint_full_batch:
        assert args.microbatch == 16
        # First establish that recomputation itself leaves the gradients unchanged.
        # Use the identical 16 target recordings while retaining 4 samples per physical pass.
        x,y = collate([trainset[i] for i in order[0][:16]])
        def gradients(physical):
            opt.zero_grad(set_to_none=True)
            den = int(y.ne(-100).sum()); total_loss = 0.
            for start in range(0,16,physical):
                labels = y[start:start+physical]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss=m(input_features=x[start:start+physical].cuda(),labels=labels.cuda()).loss
                weight=int(labels.ne(-100).sum())/den
                (loss*weight).backward();total_loss+=float(loss.detach())*weight
            return total_loss,[p.grad.detach().cpu().float().clone() for p in params]
        no_checkpoint, reference=gradients(4)
        no_checkpoint_repeat, repeat_reference=gradients(4)
        def compare(left,right):
            lhs=torch.cat([t.flatten() for t in left]);rhs=torch.cat([t.flatten() for t in right])
            return dict(max_abs=float((lhs-rhs).abs().max()),relative_l2=float((lhs-rhs).norm()/lhs.norm()),
                        cosine=float(torch.nn.functional.cosine_similarity(lhs,rhs,dim=0)))
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        with_checkpoint, repeated=gradients(4)
        with_checkpoint_again,repeated_again=gradients(4)
        native_control=compare(reference,repeat_reference);checkpoint_control=compare(repeated,repeated_again)
        cross=compare(reference,repeated)
        print(json.dumps(dict(native4_loss=no_checkpoint,checkpoint4_loss=with_checkpoint,
                              native4_repeat_loss=no_checkpoint_repeat,checkpoint4_repeat_loss=with_checkpoint_again,
                              native_repeat=native_control,checkpoint_repeat=checkpoint_control,native_vs_checkpoint=cross,
                              recomputation_max_gradient_delta=cross["max_abs"],compared_tensors=len(reference))),flush=True)
        assert abs(no_checkpoint-with_checkpoint)<1e-6 and len(reference)==48
        import psutil
        from seqbn_saved_activations import offload_saved_activations
        if psutil.virtual_memory().available>=10*2**30:
            m.gradient_checkpointing_disable();torch.cuda.empty_cache()
            try:
                with offload_saved_activations(m) as traffic4:
                    offload4,host4=gradients(4)
                torch.cuda.empty_cache()
                with offload_saved_activations(m) as traffic16:
                    t=time.monotonic();offload16,host16=gradients(16);duration=time.monotonic()-t
                print(json.dumps(dict(offload4_loss=offload4,offload16_loss=offload16,
                                      native4_vs_offload4=compare(reference,host4),native4_vs_offload16=compare(reference,host16),
                                      offload16_seconds=duration,traffic4=traffic4,traffic16=traffic16)),flush=True)
                original_inputs=(x,y)
                x,y=collate([trainset[i] for i in longest[:16]])
                torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                before=target.encoder_or_decoder_hash(m,"encoder")
                dry_optimizer=torch.optim.AdamW(params,lr=0.,weight_decay=.01)
                with offload_saved_activations(m) as longest_traffic:
                    t=time.monotonic();long_offload,_=gradients(16)
                torch.nn.utils.clip_grad_norm_(params,1.);dry_optimizer.step();torch.cuda.synchronize()
                assert target.encoder_or_decoder_hash(m,"encoder")==before
                print(json.dumps(dict(offload16_longest_adamw_verified=True,longest_loss=long_offload,
                                      offload_seconds=time.monotonic()-t,longest_traffic=longest_traffic,
                                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)
                del dry_optimizer
                x,y=original_inputs
            except torch.OutOfMemoryError as problem:
                print(json.dumps(dict(host_offload_oom=str(problem))),flush=True)
                opt.zero_grad(set_to_none=True)
                x,y=collate([trainset[i] for i in order[0][:16]])
            torch.cuda.empty_cache()
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        full_loss,full_gradients=gradients(16)
        delta_norm=sum(float((a-b).square().sum()) for a,b in zip(reference,full_gradients))**.5
        ref_norm=sum(float(a.square().sum()) for a in reference)**.5
        print(json.dumps(dict(checkpoint16_loss=full_loss,native4_loss=no_checkpoint,
                              microbatch_relative_gradient_l2=delta_norm/ref_norm,
                              physical4_vs_16=compare(reference,full_gradients),
                              microbatch_max_gradient_delta=max(float((a-b).abs().max()) for a,b in zip(reference,full_gradients)))),flush=True)
    started = time.monotonic()
    for indices in [order[0][:16], longest[:16]]:
        x, y = collate([trainset[i] for i in indices]); den = int(y.ne(-100).sum())
        opt.zero_grad(set_to_none=True)
        for start in range(0, 16, args.microbatch):
            labels = y[start:start+args.microbatch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(input_features=x[start:start+args.microbatch].cuda(), labels=labels.cuda()).loss
            (loss * (int(labels.ne(-100).sum()) / den)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step(); torch.cuda.synchronize()
    print(json.dumps(dict(training_verified=True, microbatch=args.microbatch,
                          two_updates_seconds=time.monotonic()-started,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)), flush=True)
    validation_rows=data["val"] if args.checkpoint_full_batch else data["val"][:2*args.val_batch]
    _,native_hypotheses=train_adapter.evaluate(m,p,make_normalizer(p.tokenizer),validation_rows,args.val_batch,0)
    print(json.dumps(dict(validation_verified=True, batch=args.val_batch,
                          validation_rows=len(validation_rows),
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)), flush=True)
    if args.checkpoint_full_batch and args.val_batch==32:
        from seqbn_generation_cache import offload_validation_cross_cache
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        with offload_validation_cross_cache(m) as traffic:
            _,restored=train_adapter.evaluate(m,p,make_normalizer(p.tokenizer),validation_rows[:64],32,0)
        assert traffic["prefills"]==24 and traffic["restored_bytes"]>0
        print(json.dumps(dict(offloaded_validation_rows=len(restored),
                              raw_transcript_mismatches=sum(a!=b for a,b in zip(native_hypotheses[:64],restored)),
                              cache_traffic=traffic,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)),flush=True)


if __name__ == "__main__":
    main()
