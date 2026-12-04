#!/usr/bin/env python3
"""
LoRA fine-tuning of Whisper on L2-ARCTIC (sentence- and speaker-disjoint split).

Example:
    python3 scripts/train_lora.py --out_dir runs/lora_r32_lr5e-4 --rank 32 --alpha 64 --lr 5e-4

What it does
- Wraps openai/whisper-small with LoRA on the attention projections and FFN layers
  of both encoder and decoder (configurable with --target_modules).
- Trains on l2_train (optionally a speaker-stratified fraction via --train_fraction).
- Every --eval_every steps: greedy-decodes l2_val (target, used for model selection) and a
  fixed subset of LibriSpeech dev-clean (forgetting monitor, not used for selection).
- Keeps the adapter with the best l2_val WER in <out_dir>/best, plus <out_dir>/last.
- Writes <out_dir>/log.jsonl (per-step metrics) and <out_dir>/train_summary.json
  (trainable params, peak GPU memory, wall-clock time, best step/WER).

Final test-set numbers are produced separately with scripts/eval_whisper.py --adapter <out_dir>/best.
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_common import (SAMPLE_RATE, corpus_wer, load_audio, make_normalizer,  # noqa: E402
                        patch_peft_torchao, read_manifest, utterance_stats)

DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


def lora_targets(modules, scope):
    """List of names (both) or a full-match regex restricted to encoder/decoder layers.
    Anchored on 'model.encoder.layers' because decoder cross-attention is named 'encoder_attn'."""
    if scope == "both":
        return modules
    alt = "|".join(modules)
    return rf"model\.{scope}\.layers\.\d+\..*({alt})"


# ----------------------------------------------------------------------------- data
class TrainSet(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        return load_audio(x["audio"]), x["text"]


class EvalSet(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return i, load_audio(self.items[i]["audio"])


def make_train_collate(processor, sot_id):
    fe, tok = processor.feature_extractor, processor.tokenizer

    def collate(batch):
        audios, texts = zip(*batch)
        feats = fe(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        label_ids = [tok(t).input_ids for t in texts]
        # The model prepends decoder_start_token_id (<|startoftranscript|>) itself when shifting labels.
        label_ids = [ids[1:] if ids and ids[0] == sot_id else ids for ids in label_ids]
        max_len = max(len(ids) for ids in label_ids)
        labels = torch.full((len(label_ids), max_len), -100, dtype=torch.long)
        for k, ids in enumerate(label_ids):
            labels[k, :len(ids)] = torch.tensor(ids)
        return feats, labels
    return collate


def make_eval_collate(processor):
    fe = processor.feature_extractor

    def collate(batch):
        idx, audios = zip(*batch)
        return list(idx), fe(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    return collate


def subsample_by_speaker(items, fraction, seed):
    """Keep `fraction` of each speaker's utterances (for data-amount experiments)."""
    if fraction >= 1.0:
        return items
    rng = random.Random(seed)
    by_spk = defaultdict(list)
    for x in items:
        by_spk[x["speaker_id"]].append(x)
    out = []
    for spk in sorted(by_spk):
        group = by_spk[spk][:]
        rng.shuffle(group)
        out += group[:max(1, round(len(group) * fraction))]
    return out


# ----------------------------------------------------------------------------- eval
def eval_subset(name, n, seed):
    """In-training eval decodes 30 s windows only, so utterances > 30 s (a few in LibriSpeech)
    are excluded here; they would be truncated and dominate the WER. Final numbers come from
    eval_whisper.py, which decodes them with long-form decoding."""
    items = [x for x in read_manifest(name) if x["duration"] <= 30.0]
    if n and n < len(items):
        rng = np.random.default_rng(seed)
        items = [items[i] for i in sorted(rng.choice(len(items), size=n, replace=False))]
    return items


@torch.no_grad()
def evaluate(model, processor, normalize, items, batch_size, num_workers):
    model.eval()
    loader = DataLoader(EvalSet(items), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=make_eval_collate(processor))
    hyps = [None] * len(items)
    for idx, feats in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(input_features=feats.to("cuda"), language="en", task="transcribe",
                                 num_beams=1, do_sample=False, use_cache=True)
        for j, t in zip(idx, processor.batch_decode(out, skip_special_tokens=True)):
            hyps[j] = t.strip()
    stats = [utterance_stats(normalize(x["text"]), normalize(h)) for x, h in zip(items, hyps)]
    model.train()
    return corpus_wer(stats, n_boot=0)["wer"], hyps


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--out_dir", required=True)
    # LoRA
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--target_modules", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--lora_scope", default="both", choices=["both", "encoder", "decoder"],
                    help="encoder = acoustic adaptation only; the decoder (language model) stays frozen")
    ap.add_argument("--spec_augment", action="store_true",
                    help="Enable Whisper's built-in SpecAugment (time/feature masking) during training")
    # data
    ap.add_argument("--train_set", default="l2_train")
    ap.add_argument("--train_fraction", type=float, default=1.0)
    ap.add_argument("--val_set", default="l2_val")
    ap.add_argument("--val_max_samples", type=int, default=None, help="Default: full l2_val (1007 utts)")
    ap.add_argument("--src_dev_set", default="ls_dev")
    ap.add_argument("--src_dev_samples", type=int, default=300, help="0 disables the forgetting monitor")
    # optimisation
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max_steps", type=int, default=None, help="Overrides --epochs")
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--patience", type=int, default=4, help="Evals without l2_val improvement before stopping")
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=18781)
    ap.add_argument("--backup_dir", default="/content/drive/MyDrive/18781_project/runs",
                    help="After every eval, copy out_dir here (skipped if the parent dir does not exist)")
    args = ap.parse_args()

    patch_peft_torchao()
    from peft import LoraConfig, get_peft_model
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              get_linear_schedule_with_warmup)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- model
    processor = WhisperProcessor.from_pretrained(args.model)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(args.model)  # fp32 master weights
    model.config.use_cache = False
    if args.spec_augment:
        # Whisper's SpecAugment is only active in train mode; values follow common Whisper fine-tuning setups.
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_time_length = 10
        model.config.mask_feature_prob = 0.05
        model.config.mask_feature_length = 10
    sot_id = model.config.decoder_start_token_id
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha,
                                             lora_dropout=args.lora_dropout,
                                             target_modules=lora_targets(args.target_modules, args.lora_scope),
                                             bias="none"))
    n_enc = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".encoder." in n)
    print(f"LoRA scope: {args.lora_scope} | encoder trainable: {n_enc:,}")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.2f}%)")
    model.to("cuda").train()
    normalize = make_normalizer(processor.tokenizer)

    # ---- data
    train_items = subsample_by_speaker(read_manifest(args.train_set), args.train_fraction, args.seed)
    val_items = eval_subset(args.val_set, args.val_max_samples, args.seed)
    src_items = eval_subset(args.src_dev_set, args.src_dev_samples, args.seed) if args.src_dev_samples else []
    print(f"train: {len(train_items)} utts ({sum(x['duration'] for x in train_items) / 3600:.2f} h) | "
          f"val: {len(val_items)} | src-dev monitor: {len(src_items)}")

    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TrainSet(train_items), batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, generator=g, persistent_workers=args.num_workers > 0,
                        collate_fn=make_train_collate(processor, sot_id))
    steps_per_epoch = len(loader) // args.grad_accum
    total_steps = args.max_steps or math.ceil(args.epochs * steps_per_epoch)
    print(f"steps/epoch: {steps_per_epoch} | total steps: {total_steps} | "
          f"effective batch: {args.batch_size * args.grad_accum}")

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, args.warmup_steps, total_steps)

    log_f = open(out_dir / "log.jsonl", "w")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    backup = Path(args.backup_dir) / out_dir.name if args.backup_dir else None
    if backup and not backup.parent.parent.exists():
        print(f"[backup] {backup.parent.parent} not found (Drive not mounted?) -> backup disabled")
        backup = None
    elif backup:
        print(f"[backup] syncing {out_dir} -> {backup} after every eval")

    def sync_backup():
        if backup:
            try:
                shutil.copytree(out_dir, backup, dirs_exist_ok=True)
            except Exception as e:  # noqa: BLE001 - a Drive hiccup must not kill training
                print(f"[backup] failed: {e}")

    def run_eval(step):
        t = time.time()
        val_wer, _ = evaluate(model, processor, normalize, val_items, args.eval_batch_size, args.num_workers)
        rec = {"step": step, "val_wer": round(val_wer, 3)}
        if src_items:
            rec["src_dev_wer"] = round(evaluate(model, processor, normalize, src_items,
                                                args.eval_batch_size, args.num_workers)[0], 3)
        rec["eval_sec"] = round(time.time() - t, 1)
        log(rec)
        print(f"[eval] step {step}: l2_val WER {rec['val_wer']:.2f}%"
              + (f" | ls_dev WER {rec['src_dev_wer']:.2f}%" if src_items else "")
              + f" ({rec['eval_sec']}s)", flush=True)
        return rec

    # ---- step-0 reference (unadapted model; LoRA B is zero-initialised)
    torch.cuda.reset_peak_memory_stats()
    best = run_eval(0)
    best_wer, best_step, bad_evals = best["val_wer"], 0, 0
    model.save_pretrained(out_dir / "best")
    sync_backup()

    # ---- train
    step, micro, t_train, train_time = 0, 0, time.time(), 0.0
    running, n_running = 0.0, 0
    done = False
    optim.zero_grad(set_to_none=True)
    while not done:
        for feats, labels in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=feats.to("cuda", non_blocking=True),
                             labels=labels.to("cuda", non_blocking=True)).loss
            (loss / args.grad_accum).backward()
            running += loss.item()
            n_running += 1
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1

            if step % 25 == 0:
                rec = {"step": step, "loss": round(running / n_running, 4), "lr": sched.get_last_lr()[0]}
                log(rec)
                print(f"step {step}/{total_steps} loss {rec['loss']:.4f} lr {rec['lr']:.2e}", flush=True)
                running, n_running = 0.0, 0

            if step % args.eval_every == 0 or step == total_steps:
                train_time += time.time() - t_train
                rec = run_eval(step)
                if rec["val_wer"] < best_wer:
                    best_wer, best_step, bad_evals = rec["val_wer"], step, 0
                    model.save_pretrained(out_dir / "best")
                    print(f"  -> new best, saved to {out_dir / 'best'}")
                else:
                    bad_evals += 1
                    if bad_evals >= args.patience:
                        print(f"Early stopping: no l2_val improvement for {bad_evals} evals")
                        done = True
                sync_backup()
                t_train = time.time()
            if step >= total_steps or done:
                done = True
                break

    model.save_pretrained(out_dir / "last")
    step0_wer = json.loads((out_dir / "log.jsonl").read_text().splitlines()[0])["val_wer"]
    summary = {
        "method": "lora", "rank": args.rank, "alpha": args.alpha, "target_modules": args.target_modules,
        "lora_scope": args.lora_scope, "spec_augment": args.spec_augment,
        "lr": args.lr, "train_fraction": args.train_fraction, "train_utts": len(train_items),
        "trainable_params": n_train, "total_params": n_total,
        "trainable_pct": round(100 * n_train / n_total, 3),
        "steps_run": step, "best_step": best_step, "best_val_wer": best_wer, "step0_val_wer": step0_wer,
        "train_time_sec": round(train_time, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    sync_backup()
    print(json.dumps(summary, indent=2))
    print(f"\nNext: python3 scripts/eval_whisper.py --adapter {out_dir / 'best'} "
          f"--sets l2_val l2_test ls_dev ls_test --batch_size 64 --out_dir results/{out_dir.name}")


if __name__ == "__main__":
    main()
