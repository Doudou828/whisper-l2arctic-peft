"""Fit one frozen sequential Whisper full-FT or decoder-prompt stage on its target speakers."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_whisper import evaluate_dataset, load_audio, load_manifest, sha256, synchronize, write_json
from scripts.soft_prompt import attach_soft_prompt, load_soft_prompt, prompt_parameter
from scripts.soft_prompt import teacher_forcing_batch as prompt_teacher
from scripts.train_full import teacher_forcing_batch as full_teacher
from scripts.train_soft_prompt import frozen_fingerprint
from scripts.training_checkpoint import publish_checkpoint, publish_full_checkpoint, resolve_checkpoint

OUT = ROOT / "runs/sequential_sft_prompt_18781"
DATA = ROOT / "data/followup_18781"
BASE = ROOT / "models/whisper-small"
SEED = 18781
BATCH = 16
EPOCHS = 3
WARMUP = 50


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def weight_file(state):
    if state["kind"] == "base":
        return BASE / "model.safetensors"
    name = "soft_prompt.safetensors" if state["kind"] == "prompt" else "model.safetensors"
    return ROOT / state["checkpoint"] / name


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def validation(model, processor, rows, dest, epoch):
    dest.mkdir(exist_ok=False)
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    args = argparse.Namespace(resume=False, batch_size=16, device="cuda", num_beams=1, max_new_tokens=424)
    model.eval()
    start = time.perf_counter()
    score = evaluate_dataset("l2_val_dual", rows, dest, model, processor, normalizer, torch, args, torch.float32)
    if score["utterances"] != len(rows):
        raise ValueError(f"Wrong validation size for epoch {epoch}")
    return {"epoch":epoch, "wer_percent":score["wer_percent"], "utterances":score["utterances"],
            "reference_words":score["reference_words"], "validation_seconds":time.perf_counter()-start,
            "predictions":str((dest/"l2_val_dual.predictions.jsonl").relative_to(ROOT))}


def train_stage(method, stage, attempt):
    started = now()
    torch.manual_seed(SEED+stage-1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    full = method=="sft"
    micro = 1 if full else 4
    lr = 1e-5 if full else 1e-3
    frozen = read(OUT/"protocol.json")
    for filename, expected_hash in frozen["code_sha256"].items():
        if sha256(ROOT/"scripts"/filename)!=expected_hash:
            raise ValueError(f"Training code changed: {filename}")
    order_file=OUT/f"stage{stage}_order_indices.json"
    if sha256(order_file)!=frozen["order_sha256"][order_file.name]:
        raise ValueError(f"Frozen order file changed: {order_file}")
    epoch_orders=read(order_file)
    stage_dir = OUT/method/f"stage{stage}"
    previous = read(OUT/method/f"stage{stage-1}"/"deployment.json") if stage>1 else read(OUT/"stage0.json")
    if sha256(weight_file(previous))!=previous["deployed_weights_sha256"]:
        raise ValueError("Incoming checkpoint hash mismatch")
    train_path=DATA/f"stage{stage}_train.jsonl"
    val_path=DATA/f"stage{stage}_val.jsonl"
    train, val = load_manifest(train_path), load_manifest(val_path)
    for path in (train_path,val_path):
        if sha256(path)!=frozen["manifests_sha256"][path.name]:
            raise ValueError(f"Manifest differs from frozen protocol: {path}")
    base_hashes=read(ROOT/"runs/data_efficiency_18781/fit_sft_100/config.json")["base_model_sha256"]
    if any(sha256(BASE/name)!=digest for name,digest in base_hashes.items()):
        raise ValueError("Pinned base model files changed")
    processor=WhisperProcessor.from_pretrained(BASE,local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
    source=ROOT/previous["checkpoint"] if previous["kind"]=="full" else BASE
    model=WhisperForConditionalGeneration.from_pretrained(source,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
    model.generation_config.forced_decoder_ids=None
    model.config.forced_decoder_ids=None
    if previous["kind"]=="prompt":
        model=load_soft_prompt(model,ROOT/previous["checkpoint"])
    model.to("cuda")
    scores=[validation(model, processor, val, attempt/"validation_epoch_0", 0)]
    if full:
        model.requires_grad_(True)
        model.config.apply_spec_augment=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        teacher_inputs=full_teacher
    else:
        if previous["kind"]=="base":
            attach_soft_prompt(model,20,SEED)
        teacher_inputs=prompt_teacher
    model.to("cuda")
    trainable=[p for p in model.parameters() if p.requires_grad]
    actual=sum(p.numel() for p in trainable)
    if actual!=(241734912 if full else 15360):
        raise ValueError(f"Unexpected trainable parameter count {actual}")
    frozen_before=None if full else frozen_fingerprint(model)
    optimizer=torch.optim.AdamW(trainable,lr=lr,weight_decay=0,**({"foreach":False} if full else {}))
    groups_per_epoch=math.ceil(len(train)/BATCH)
    total_steps=EPOCHS*groups_per_epoch
    def scale(step):
        if step<WARMUP:
            return (step+1)/WARMUP
        progress=min(1,max(0,(step-WARMUP)/max(1,total_steps-WARMUP)))
        return .1+.9*.5*(1+math.cos(math.pi*progress))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,scale)
    best_wer=scores[0]["wer_percent"]
    best_epoch=0
    candidate={k:previous[k] for k in ("kind","checkpoint","deployed_weights_sha256")}
    step=0
    peak_alloc=0
    peak_reserved=0
    fit_seconds=0.0
    order_hashes=[]
    source_hash=previous["deployed_weights_sha256"]
    init={"method":method,"stage":stage,"incoming_checkpoint":previous["checkpoint"],"incoming_kind":previous["kind"],
          "incoming_weights_sha256":source_hash,"base_model_sha256":base_hashes,"seed":SEED,"training_seed":SEED+stage-1,
          "model":str(BASE),"max_new_tokens":424, "transformers":transformers.__version__,
          "train_manifest_sha256":sha256(train_path),"val_manifest_sha256":sha256(val_path),
          "checkpoint_rule":"lowest current-stage validation corpus WER among deployed incoming state and three epochs; exact ties retain earlier candidate"}
    write_json(attempt/"config.json",init)
    with (attempt/"training_log.jsonl").open("x",buffering=1) as log:
        for epoch in range(1,EPOCHS+1):
            model.train(full)
            order=epoch_orders[epoch-1]
            seen=[]
            torch.cuda.reset_peak_memory_stats()
            synchronize(torch,"cuda")
            epoch_start=time.perf_counter()
            for begin in range(0,len(train),BATCH):
                batch=[train[i] for i in order[begin:begin+BATCH]]
                seen.extend(row["id"] for row in batch)
                target=teacher_inputs(model,processor.tokenizer,[r["text"] for r in batch],"cuda")
                total_tokens=int((target["labels"]!=-100).sum().item())
                optimizer.zero_grad(set_to_none=True)
                loss_sum=0.
                for offset in range(0,len(batch),micro):
                    part=batch[offset:offset+micro]
                    audios=[]
                    for row in part:
                        audio,duration=load_audio(ROOT/row["audio"])
                        if duration>30:
                            raise ValueError(f"Overlong training recording {row['id']}")
                        audios.append(audio)
                    features=processor.feature_extractor(audios,sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
                    inputs={k:v[offset:offset+len(part)] for k,v in target.items()}
                    token_count=int((inputs["labels"]!=-100).sum().item())
                    if full:
                        loss=model(input_features=features,**inputs,use_cache=False).loss
                    else:
                        with torch.no_grad():
                            encoder=model.model.encoder(features,return_dict=True)
                        loss=model(encoder_outputs=encoder,**inputs,use_cache=False).loss
                    if not torch.isfinite(loss):
                        raise ValueError(f"Nonfinite loss at step {step}")
                    (loss*(token_count/total_tokens)).backward()
                    loss_sum+=float(loss.detach())*token_count
                    del loss,features,inputs
                norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.,**({"foreach":False} if full else {})))
                if not math.isfinite(norm):
                    raise ValueError(f"Nonfinite gradient at step {step}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step+=1
                log.write(json.dumps({"epoch":epoch,"step":step,"examples":len(batch),"loss":loss_sum/total_tokens,
                                      "gradient_norm":norm,"lr":scheduler.get_last_lr()[0]})+"\n")
                if step%50==0 or step==1:
                    print(f"{method} stage {stage} epoch {epoch} step {step}/{total_steps}: loss {loss_sum/total_tokens:.4f}",flush=True)
            synchronize(torch,"cuda")
            fit_seconds+=time.perf_counter()-epoch_start
            peak_alloc=max(peak_alloc,torch.cuda.max_memory_allocated())
            peak_reserved=max(peak_reserved,torch.cuda.max_memory_reserved())
            order_hashes.append({"epoch":epoch,"records":len(seen),"full":digest_ids(seen),
                                 "drop_last_prefix":digest_ids(seen[:len(seen)//BATCH*BATCH])})
            score=validation(model,processor,val,attempt/f"validation_epoch_{epoch}",epoch)
            scores.append(score)
            wer=score["wer_percent"]
            if wer < best_wer:
                best_wer,best_epoch=wer,epoch
                config={**init,"global_step":step,"best_epoch":epoch,"best_val_wer":wer}
                if full:
                    snapshot=publish_full_checkpoint(model,attempt/"best",config)
                    kind="full"
                else:
                    snapshot=publish_checkpoint(model,attempt/"best",config)
                    kind="prompt"
                candidate={"kind":kind,"checkpoint":str(snapshot.relative_to(ROOT))}
                candidate["deployed_weights_sha256"]=sha256(weight_file(candidate))
            print(f"{method} stage {stage}, epoch {epoch}: current-pair validation {wer:.5f}% (best epoch {best_epoch})",flush=True)
    if not full and frozen_fingerprint(model)!=frozen_before:
        raise ValueError("Frozen prompt backbone changed")
    if len(scores)!=4 or best_epoch!=min(range(4),key=lambda i:scores[i]["wer_percent"]):
        raise ValueError("Checkpoint selection mismatch")
    if order_hashes!=read(OUT/"expected_order_sha256.json")[f"stage{stage}"]:
        raise ValueError("Observed recording stream differs from reconstructed LoRA order")
    if step!=total_steps or sha256(weight_file(candidate))!=candidate["deployed_weights_sha256"]:
        raise ValueError("Incomplete stage or corrupted deployed weights")
    if best_epoch and resolve_checkpoint(attempt/"best",training=False)!=ROOT/candidate["checkpoint"]:
        raise ValueError("The selected checkpoint does not match its versioned pointer")
    flag={"full":"--full-checkpoint","prompt":"--soft-prompt"}.get(candidate["kind"])
    receipt={**candidate,"method":method,"stage":stage,"incoming_checkpoint":previous["checkpoint"],
             "incoming_kind":previous["kind"],"incoming_weights_sha256":source_hash,
             "best_step":best_epoch*groups_per_epoch,"best_epoch":best_epoch,"best_val_wer":best_wer,
             "validation":scores,"order_hashes":order_hashes,"train_recordings":len(train),"target_presentations":len(train)*EPOCHS,
             "steps":step,"effective_batch_size":BATCH,"microbatch_size":micro,"grad_accumulation":BATCH//micro,
             "trainable_parameters":actual,"fit_seconds":fit_seconds,"validation_seconds":sum(s["validation_seconds"] for s in scores),
             "peak_train_allocated_bytes":peak_alloc,"peak_train_reserved_bytes":peak_reserved,
             "started_utc":started,"finished_utc":now(),"attempt":str(attempt.relative_to(ROOT)),
             "eval_checkpoint_args":[flag,candidate["checkpoint"]] if flag else [],"frozen_backbone_sha256":frozen_before,
             "gpu":torch.cuda.get_device_name(0),"max_updates":total_steps}
    write_json(attempt/"fit_summary.json",receipt)
    write_json(stage_dir/"deployment.json",receipt)
    print(f"Published {stage_dir/'deployment.json'}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("prompt","sft"))
    parser.add_argument("stage",choices=(1,2,3),type=int)
    parser.add_argument("attempt",type=Path)
    args=parser.parse_args()
    try:
        train_stage(args.method,args.stage,args.attempt.resolve())
    except torch.OutOfMemoryError as error:
        print(f"CUDA out of memory, stage will retry from its verified incoming checkpoint: {error}",flush=True)
        raise SystemExit(75)

