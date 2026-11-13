#!/usr/bin/env python3
"""
Evaluate a Whisper model (optionally with a PEFT adapter) on named eval sets.

Baseline:
    python3 scripts/eval_whisper_legacy.py --sets l2_val l2_test ls_dev ls_test \
        --out_dir results/baseline_whisper-small

Adapted model (LoRA etc.):
    python3 scripts/eval_whisper_legacy.py --adapter runs/lora_r32/best --sets l2_test ls_test \
        --out_dir results/lora_r32

Decoding: greedy, language=en, task=transcribe, no timestamps. Utterances longer than 30 s
(only a handful in LibriSpeech) are decoded with Whisper's sequential long-form decoding
instead of being silently truncated.

Outputs (out_dir):
    <set>.hyp.jsonl   per-utterance refs / hyps / error counts
    summary.json      WER (Whisper EnglishTextNormalizer), S/D/I, bootstrap CI, per-accent WER,
                      runtime and real-time factor
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_common import (EVAL_SETS, SAMPLE_RATE, corpus_wer, load_audio,  # noqa: E402
                        make_normalizer, read_manifest, utterance_stats)

MAX_SHORT_SEC = 30.0


class AudioSet(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return i, load_audio(self.items[i]["audio"])


def make_collate(feature_extractor):
    def collate(batch):
        idx, audios = zip(*batch)
        feats = feature_extractor(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        return list(idx), feats.input_features
    return collate


def load_model(args):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from asr_common import patch_peft_torchao
        patch_peft_torchao()
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.to("cuda").eval()
    return processor, model, dtype


def gen_kwargs(args):
    return dict(language="en", task="transcribe", num_beams=args.num_beams, do_sample=False)


@torch.inference_mode()
def transcribe(items, processor, model, dtype, args):
    hyps = [None] * len(items)
    short = [i for i, x in enumerate(items) if x["duration"] <= MAX_SHORT_SEC]
    long_ = [i for i, x in enumerate(items) if x["duration"] > MAX_SHORT_SEC]

    # Short-form: batched, sorted by duration so similar-length outputs share a batch.
    short.sort(key=lambda i: items[i]["duration"])
    sub = [items[i] for i in short]
    loader = DataLoader(AudioSet(sub), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=make_collate(processor.feature_extractor))
    done = 0
    for idx, feats in loader:
        out = model.generate(input_features=feats.to("cuda", dtype), **gen_kwargs(args))
        texts = processor.batch_decode(out, skip_special_tokens=True)
        for j, t in zip(idx, texts):
            hyps[short[j]] = t.strip()
        done += len(idx)
        print(f"    {done}/{len(short)}", end="\r", flush=True)
    print()

    # Long-form (> 30 s): unpadded features + sequential decoding with timestamps.
    for i in long_:
        audio = load_audio(items[i]["audio"])
        feats = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt",
                                            truncation=False, padding="longest",
                                            return_attention_mask=True)
        out = model.generate(input_features=feats.input_features.to("cuda", dtype),
                             attention_mask=feats.attention_mask.to("cuda"),
                             return_timestamps=True, **gen_kwargs(args))
        seq = out["sequences"] if isinstance(out, dict) else out
        hyps[i] = processor.batch_decode(seq, skip_special_tokens=True)[0].strip()
    return hyps, len(long_)


def summarize(items, hyps, normalize):
    per_utt, stats = [], []
    by_accent = defaultdict(list)
    for x, h in zip(items, hyps):
        ref_n, hyp_n = normalize(x["text"]), normalize(h)
        s = utterance_stats(ref_n, hyp_n)
        stats.append(s)
        if "accent" in x:
            by_accent[x["accent"]].append(s)
        per_utt.append({
            "id": x["id"], "speaker_id": x.get("speaker_id"), "accent": x.get("accent"),
            "duration": x["duration"], "ref": x["text"], "hyp": h,
            "ref_norm": ref_n, "hyp_norm": hyp_n,
            "errors": s["errors"], "words": s["words"],
        })
    res = corpus_wer(stats)
    if by_accent:
        res["per_accent"] = {a: round(corpus_wer(v, n_boot=0)["wer"], 2)
                             for a, v in sorted(by_accent.items())}
    return res, per_utt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--adapter", default=None, help="Path to a PEFT adapter dir (merged before eval)")
    ap.add_argument("--sets", nargs="+", default=["l2_val", "l2_test", "ls_test"],
                    help=f"Named sets {list(EVAL_SETS)} or manifest paths")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_beams", type=int, default=1)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_samples", type=int, default=None, help="Random subset (seeded) for quick checks")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processor, model, dtype = load_model(args)
    normalize = make_normalizer(processor.tokenizer)

    summary = {
        "config": {**vars(args), "gpu": torch.cuda.get_device_name(0),
                   "normalizer": "whisper EnglishTextNormalizer",
                   "decoding": "greedy" if args.num_beams == 1 else f"beam{args.num_beams}"},
        "results": {},
    }
    summary_path = out_dir / "summary.json"
    if summary_path.exists():  # keep results of sets evaluated in earlier runs
        summary["results"] = json.loads(summary_path.read_text()).get("results", {})

    for name in args.sets:
        items = read_manifest(name, args.max_samples)
        audio_sec = sum(x["duration"] for x in items)
        print(f"[{name}] {len(items)} utts, {audio_sec / 3600:.2f} h")
        torch.cuda.synchronize()
        t0 = time.time()
        hyps, n_long = transcribe(items, processor, model, dtype, args)
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        res, per_utt = summarize(items, hyps, normalize)
        res.update({"utts": len(items), "audio_hours": round(audio_sec / 3600, 3),
                    "long_form_utts": n_long, "decode_sec": round(elapsed, 1),
                    "rtf": round(elapsed / audio_sec, 5)})
        summary["results"][Path(name).stem if name not in EVAL_SETS else name] = res

        with open(out_dir / f"{Path(name).stem if name not in EVAL_SETS else name}.hyp.jsonl", "w",
                  encoding="utf-8") as f:
            for u in per_utt:
                f.write(json.dumps(u, ensure_ascii=False) + "\n")
        ci = res.get("ci95", [float("nan")] * 2)
        print(f"[{name}] WER={res['wer']:.2f}% [{ci[0]:.2f}, {ci[1]:.2f}]  "
              f"({elapsed:.0f}s, RTF {res['rtf']:.4f})")
        if "per_accent" in res:
            print("    per-accent:", res["per_accent"])
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== Summary ===")
    print(f"{'set':<14}{'utts':>6}{'WER':>9}{'95% CI':>18}")
    for k, r in summary["results"].items():
        ci = r.get("ci95", [float("nan")] * 2)
        print(f"{k:<14}{r['utts']:>6}{r['wer']:>8.2f}%  [{ci[0]:6.2f},{ci[1]:6.2f}]")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
