#!/usr/bin/env python3
"""
Bottleneck Adapter fine-tuning of Whisper on L2-ARCTIC (dual-disjoint split).

Team-repo layout (mirrors classmates' soft_prompt / lora split):
  adapter_model.py   -- adapter modules (like soft_prompt.py)
  train_adapter.py   -- training loop (like train_lora.py / train_soft_prompt.py)
  asr_common.py      -- shared data / WER helpers
  eval_whisper.py    -- shared evaluation

Example:
    python3 train_adapter.py --out_dir runs/adapter_bn64_lr1e-4 \\
        --bottleneck_dim 64 --lr 1e-4 --epochs 3 --placement encoder

Final test-set numbers:
    python3 eval_whisper.py --adapter runs/adapter_bn64_lr1e-4/best \\
        --sets l2_val l2_test ls_dev ls_test --batch_size 64 \\
        --out_dir results/adapter_bn64_lr1e-4
"""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_model import (  # noqa: E402
    assert_adapter_only_trainable,
    assert_no_trainable_decoder_adapters,
    assert_no_trainable_encoder_adapters,
    build_whisper_with_adapter,
    print_trainable_parameters,
    save_adapter_checkpoint,
)
from asr_common import (SAMPLE_RATE, corpus_wer, load_audio, make_normalizer,  # noqa: E402
                        read_manifest, resolve_manifest, utterance_stats)

# Prefer env var; do not hardcode secrets in git.
SWANLAB_API_KEY = ""


# ----------------------------------------------------------------------------- data
class TrainSet(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        return load_audio(x["audio"]), x["text"], x["id"]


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
        audios, texts, recording_ids = zip(*batch)
        feats = fe(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
        label_ids = [tok(t).input_ids for t in texts]
        label_ids = [ids[1:] if ids and ids[0] == sot_id else ids for ids in label_ids]
        max_len = max(len(ids) for ids in label_ids)
        labels = torch.full((len(label_ids), max_len), -100, dtype=torch.long)
        for k, ids in enumerate(label_ids):
            labels[k, :len(ids)] = torch.tensor(ids)
        return feats, labels, recording_ids
    return collate


def make_eval_collate(processor):
    fe = processor.feature_extractor

    def collate(batch):
        idx, audios = zip(*batch)
        return list(idx), fe(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    return collate


def subsample_by_speaker(items, fraction, seed):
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


def replay_batches(items, batch_size, seed):
    """Shuffle the buffer independently each pass, preserving full batches across passes."""
    order = list(range(len(items)))
    rng = random.Random(seed)
    batch = []
    while True:
        rng.shuffle(order)
        for index in order:
            batch.append(index)
            if len(batch) == batch_size:
                yield batch
                batch = []


def eval_subset(name, n, seed):
    items = [x for x in read_manifest(name) if x["duration"] <= 30.0]
    if n and n < len(items):
        rng = np.random.default_rng(seed)
        items = [items[i] for i in sorted(rng.choice(len(items), size=n, replace=False))]
    return items


def _cuda_cleanup():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@torch.no_grad()
def evaluate(model, processor, normalize, items, batch_size, num_workers):
    model.eval()
    # generate() must not leave decoder KV cache enabled for the following train step
    model.config.use_cache = False
    loader = DataLoader(EvalSet(items), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=make_eval_collate(processor))
    hyps = [None] * len(items)
    for idx, feats in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                input_features=feats.to("cuda"),
                language="en",
                task="transcribe",
                num_beams=1,
                do_sample=False,
                use_cache=True,
            )
        for j, t in zip(idx, processor.batch_decode(out, skip_special_tokens=True)):
            hyps[j] = t.strip()
        del out, feats
        _cuda_cleanup()
    stats = [utterance_stats(normalize(x["text"]), normalize(h)) for x, h in zip(items, hyps)]
    model.config.use_cache = False
    model.train()
    _cuda_cleanup()
    return corpus_wer(stats, n_boot=0)["wer"], hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--out_dir", required=True)
    # Adapter (SeqBn residual bottleneck)
    ap.add_argument("--adapter_name", default="l2_arctic_adapter")
    ap.add_argument("--bottleneck_dim", type=int, default=64,
                    help="Adapter bottleneck size; Whisper-small d_model=768 -> reduction_factor=768/bn")
    ap.add_argument("--reduction_factor", type=int, default=None,
                    help="Override reduction_factor directly (else derived from bottleneck_dim)")
    ap.add_argument("--non_linearity", default="gelu")
    ap.add_argument("--placement", default="encoder", choices=["all", "encoder", "decoder"],
                    help="encoder=encoder-only; decoder=decoder-only; all=encoder+decoder")
    # data
    ap.add_argument("--train_set", default="l2_train")
    ap.add_argument("--train_fraction", type=float, default=1.0)
    ap.add_argument("--replay_set", help="Optional source training manifest or ls_replay")
    ap.add_argument("--replay_batch_size", type=int, default=4,
                    help="Source recordings per optimizer update when replay is enabled")
    ap.add_argument("--replay_weight", type=float, default=0.2,
                    help="Fraction of the objective assigned to the source batch mean loss")
    ap.add_argument("--val_set", default="l2_val")
    ap.add_argument("--val_max_samples", type=int, default=None)
    ap.add_argument("--src_dev_set", default="ls_dev")
    ap.add_argument("--src_dev_samples", type=int, default=500, help="0 disables the forgetting monitor")
    # optimisation (recommended A2 defaults)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--max_steps", type=int, default=None, help="Overrides --epochs")
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--warmup_steps", type=int, default=None, help="Overrides --warmup_ratio if set")
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=4, help="Evals without improvement; use 0 for a fixed step budget")
    ap.add_argument("--eval_batch_size", type=int, default=8,
                    help="Keep small on T4 (16GB); generate() is much hungrier than train forward")
    ap.add_argument("--num_workers", type=int, default=0 if sys.platform == "win32" else 2)
    ap.add_argument("--seed", type=int, default=18781)
    ap.add_argument("--skip_trainable_check", action="store_true")
    # SwanLab
    ap.add_argument("--swanlab", action="store_true", help="Log metrics to SwanLab")
    ap.add_argument("--swanlab_project", default="18781-adapter")
    ap.add_argument("--swanlab_exp", default=None, help="Experiment name (default: out_dir name)")
    ap.add_argument("--swanlab_mode", default="cloud", choices=["cloud", "local", "disabled"])
    # Drive sync (weights + metrics jsonl/summary)
    ap.add_argument("--drive_sync_dir", default=None,
                    help="If set, rsync out_dir to this Drive path after evals / at end "
                         "(e.g. /content/drive/MyDrive/18781_project/runs/adapter_bn64_lr3e-4)")
    ap.add_argument("--drive_sync_every_eval", action="store_true",
                    help="Sync to Drive after every eval (default: only at end + new best)")
    args = ap.parse_args()
    if args.replay_set and (args.replay_batch_size < 1 or not 0 < args.replay_weight < 1):
        ap.error("Replay requires --replay_batch_size >= 1 and 0 < --replay_weight < 1")
    if args.patience < 0:
        ap.error("--patience must be nonnegative")

    from transformers import get_linear_schedule_with_warmup

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- SwanLab
    swan = None
    if args.swanlab and args.swanlab_mode != "disabled":
        import os
        import swanlab
        api_key = os.environ.get("SWANLAB_API_KEY") or SWANLAB_API_KEY
        if api_key:
            swanlab.login(api_key=api_key, save=False)
        else:
            print("WARNING: no SwanLab API key set (SWANLAB_API_KEY env or SWANLAB_API_KEY in train_adapter.py)")
        exp_name = args.swanlab_exp or Path(args.out_dir).name
        swan = swanlab.init(
            project=args.swanlab_project,
            experiment_name=exp_name,
            config=vars(args),
            mode=args.swanlab_mode,
        )
        print(f"SwanLab: project={args.swanlab_project} exp={exp_name} mode={args.swanlab_mode}")

    def sync_drive(reason: str = ""):
        if not args.drive_sync_dir:
            return
        dest = Path(args.drive_sync_dir)
        dest.mkdir(parents=True, exist_ok=True)
        # Prefer rsync; fall back to cp -a
        import shutil
        import subprocess
        if shutil.which("rsync"):
            cmd = ["rsync", "-a", "--delete", f"{out_dir}/", f"{dest}/"]
            subprocess.run(cmd, check=True)
        else:
            for src in out_dir.iterdir():
                target = dest / src.name
                if src.is_dir():
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.copytree(src, target)
                else:
                    shutil.copy2(src, target)
        print(f"[drive sync] {out_dir} -> {dest}" + (f" ({reason})" if reason else ""), flush=True)

    # ---- model
    model, processor, model_info = build_whisper_with_adapter(
        model_id=args.model,
        adapter_name=args.adapter_name,
        bottleneck_dim=args.bottleneck_dim,
        reduction_factor=args.reduction_factor,
        non_linearity=args.non_linearity,
        placement=args.placement,
    )
    print(model.adapter_summary())
    print_trainable_parameters(model, max_rows=40)
    if not args.skip_trainable_check:
        assert_adapter_only_trainable(model, args.adapter_name)
        if args.placement == "encoder":
            assert_no_trainable_decoder_adapters(model)
        elif args.placement == "decoder":
            assert_no_trainable_encoder_adapters(model)

    n_train = model_info["trainable_params"]
    n_total = model_info["total_params"]
    init_sha = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if "adapter" in name:
            init_sha.update(name.encode())
            init_sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    target_stream = hashlib.sha256()
    sot_id = model.config.decoder_start_token_id
    model.to("cuda").train()
    normalize = make_normalizer(processor.tokenizer)

    # ---- data
    train_items = subsample_by_speaker(read_manifest(args.train_set), args.train_fraction, args.seed)
    val_items = eval_subset(args.val_set, args.val_max_samples, args.seed)
    src_items = eval_subset(args.src_dev_set, args.src_dev_samples, args.seed) if args.src_dev_samples else []
    replay_items = read_manifest(args.replay_set) if args.replay_set else []
    replay_weight = args.replay_weight if args.replay_set else 0.0
    collate = make_train_collate(processor, sot_id)
    replay_seen = set()
    replay_seconds = 0.0
    replay_count = 0
    replay_long_ids = []
    replay_manifest_count = len(replay_items)
    if args.replay_set:
        replay_ids = {r["id"] for r in replay_items}
        if not replay_items or len(replay_ids) != len(replay_items):
            raise ValueError("Replay manifest must contain distinct recording IDs")
        for split in (args.train_set, args.val_set, args.src_dev_set, "ls_test"):
            if replay_ids.intersection(r["id"] for r in read_manifest(split)):
                raise ValueError(f"Replay recording IDs overlap with {split}")
        # A full transcript for truncated audio gives the wrong training target.
        replay_long_ids = [r["id"] for r in replay_items if r["duration"] > 30.0]
        replay_items = [r for r in replay_items if r["duration"] <= 30.0]
        if not replay_items:
            raise ValueError("Replay manifest has no recordings within the 30-second training window")
        print(f"Replay: {len(replay_items)} eligible of {replay_manifest_count} manifest recordings")
        replay_data = TrainSet(replay_items)
        replay_order = replay_batches(replay_items, args.replay_batch_size, args.seed + 1)
    print(f"train: {len(train_items)} utts ({sum(x['duration'] for x in train_items) / 3600:.2f} h) | "
          f"val: {len(val_items)} | src-dev monitor: {len(src_items)}")

    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TrainSet(train_items), batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, generator=g, persistent_workers=args.num_workers > 0,
                        collate_fn=collate)
    if not len(loader):
        raise ValueError("Target training manifest cannot supply a full microbatch")
    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = args.max_steps or math.ceil(args.epochs * steps_per_epoch)
    warmup_steps = (args.warmup_steps if args.warmup_steps is not None
                    else max(1, int(args.warmup_ratio * total_steps)))
    print(f"steps/epoch: {steps_per_epoch} | total steps: {total_steps} | warmup: {warmup_steps} | "
          f"effective batch: {args.batch_size * args.grad_accum}")

    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(optim, warmup_steps, total_steps)

    log_f = open(out_dir / "log.jsonl", "w")

    def log(rec):
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if swan is not None:
            import swanlab
            step = rec.get("step")
            payload = {}
            if "loss" in rec:
                payload["train/loss"] = rec["loss"]
            if "lr" in rec:
                payload["train/lr"] = rec["lr"]
            if "val_wer" in rec:
                payload["val/l2_val_wer"] = rec["val_wer"]
            if "src_dev_wer" in rec:
                payload["val/ls_dev_wer"] = rec["src_dev_wer"]
            if "eval_sec" in rec:
                payload["val/eval_sec"] = rec["eval_sec"]
            if payload:
                swanlab.log(payload, step=step)

    def save_ckpt(tag: str):
        save_adapter_checkpoint(
            model,
            out_dir / tag,
            args.adapter_name,
            extra_meta={
                "placement": args.placement,
                "bottleneck_dim": model_info["bottleneck_dim"],
                "reduction_factor": model_info["reduction_factor"],
                "non_linearity": args.non_linearity,
                "base_model": args.model,
            },
        )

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
        if args.drive_sync_every_eval:
            sync_drive(f"eval step {step}")
        return rec

    # ---- step-0 reference (adapter near-identity init)
    torch.cuda.reset_peak_memory_stats()
    best = run_eval(0)
    best_wer, best_step, bad_evals = best["val_wer"], 0, 0
    save_ckpt("best")
    _cuda_cleanup()

    # ---- train
    step, micro, t_train, train_time = 0, 0, time.time(), 0.0
    target_loss_sum, source_loss_sum = 0.0, 0.0
    target_window, source_window, window_micro, window_steps = 0.0, 0.0, 0, 0
    done = False
    optim.zero_grad(set_to_none=True)
    while not done:
        for feats, labels, recording_ids in loader:
            target_stream.update(("\n".join(recording_ids) + "\n").encode())
            model.config.use_cache = False
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=feats.to("cuda", non_blocking=True),
                             labels=labels.to("cuda", non_blocking=True)).loss
            (loss * ((1 - replay_weight) / args.grad_accum)).backward()
            target_value = loss.detach().item()
            target_window += target_value
            target_loss_sum += target_value
            window_micro += 1
            micro += 1
            del loss
            if micro % args.grad_accum:
                continue
            if args.replay_set:
                indices = next(replay_order)
                src_feats, src_labels, _ = collate([replay_data[i] for i in indices])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    source_loss = model(input_features=src_feats.to("cuda"), labels=src_labels.to("cuda")).loss
                (source_loss * replay_weight).backward()
                source_value = source_loss.detach().item()
                source_window += source_value
                source_loss_sum += source_value
                replay_seen.update(indices)
                replay_count += len(indices)
                replay_seconds += sum(replay_items[i]["duration"] for i in indices)
                del src_feats, src_labels, source_loss
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            window_steps += 1

            if step % 25 == 0:
                target_mean = target_window / window_micro
                source_mean = source_window / window_steps
                joint_mean = (1 - replay_weight) * target_mean + replay_weight * source_mean
                rec = {"step": step, "loss": round(joint_mean, 4),
                       "lr": sched.get_last_lr()[0], "target_loss": round(target_mean, 4)}
                if args.replay_set:
                    rec.update(source_loss=round(source_mean, 4), replay_presentations=replay_count)
                log(rec)
                print(f"step {step}/{total_steps} loss {rec['loss']:.4f} lr {rec['lr']:.2e}", flush=True)
                target_window, source_window, window_micro, window_steps = 0.0, 0.0, 0, 0

            if step % args.eval_every == 0 or step == total_steps:
                train_time += time.time() - t_train
                optim.zero_grad(set_to_none=True)
                _cuda_cleanup()
                rec = run_eval(step)
                if rec["val_wer"] < best_wer:
                    best_wer, best_step, bad_evals = rec["val_wer"], step, 0
                    save_ckpt("best")
                    print(f"  -> new best, saved to {out_dir / 'best'}")
                    sync_drive(f"new best step {step}")
                else:
                    bad_evals += 1
                    if args.patience and bad_evals >= args.patience:
                        print(f"Early stopping: no l2_val improvement for {bad_evals} evals")
                        done = True
                _cuda_cleanup()
                t_train = time.time()
            if step >= total_steps or done:
                done = True
                break

    save_ckpt("last")
    step0_wer = json.loads((out_dir / "log.jsonl").read_text().splitlines()[0])["val_wer"]
    summary = {
        "method": "adapter_seq_bn",
        "adapter_name": args.adapter_name,
        "placement": args.placement,
        "bottleneck_dim": model_info["bottleneck_dim"],
        "reduction_factor": model_info["reduction_factor"],
        "non_linearity": args.non_linearity,
        "lr": args.lr,
        "train_fraction": args.train_fraction,
        "train_utts": len(train_items),
        "trainable_params": n_train,
        "total_params": n_total,
        "trainable_pct": model_info["trainable_pct"],
        "steps_run": step,
        "initial_adapter_sha256": init_sha.hexdigest(),
        "target_recording_stream_sha256": target_stream.hexdigest(),
        "target_presentations": micro * args.batch_size,
        "mean_target_microbatch_loss": target_loss_sum / micro,
        "mean_source_batch_loss": source_loss_sum / step if args.replay_set else None,
        "replay_set": args.replay_set,
        "replay_weight": replay_weight,
        "replay_manifest_sha256": hashlib.sha256(resolve_manifest(args.replay_set).read_bytes()).hexdigest() if args.replay_set else None,
        "replay_manifest_recordings": replay_manifest_count,
        "replay_excluded_overlong_ids": replay_long_ids,
        "replay_buffer_recordings": len(replay_items),
        "replay_buffer_hours": sum(r["duration"] for r in replay_items) / 3600,
        "replay_presentations": replay_count,
        "replay_unique_recordings": len(replay_seen),
        "replay_unique_hours": sum(replay_items[i]["duration"] for i in replay_seen) / 3600,
        "replay_cumulative_hours": replay_seconds / 3600,
        "best_step": best_step,
        "best_val_wer": best_wer,
        "step0_val_wer": step0_wer,
        "train_time_sec": round(train_time, 1),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2),
        "gpu": torch.cuda.get_device_name(0),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if swan is not None:
        import swanlab
        swanlab.log({
            "summary/best_val_wer": best_wer,
            "summary/step0_val_wer": step0_wer,
            "summary/best_step": best_step,
            "summary/trainable_params": n_train,
            "summary/peak_gpu_mem_gb": summary["peak_gpu_mem_gb"],
        }, step=step)
        swanlab.finish()
    sync_drive("train end")
    print(f"\nNext: python3 scripts/eval_whisper.py --adapter {out_dir / 'best'} "
          f"--sets l2_val l2_test ls_dev ls_test --batch_size 64 --out_dir results/{out_dir.name}")


if __name__ == "__main__":
    main()
