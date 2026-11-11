"""
Shared utilities for Whisper adaptation experiments (CMU 18-781 project).

- Named evaluation sets -> manifest paths
- Manifest reading, 16 kHz audio loading
- Text normalization (Whisper EnglishTextNormalizer)
- Word-level edit distance with S/D/I counts, corpus WER, bootstrap CI
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Sentence- and speaker-disjoint L2-ARCTIC splits (split_l2arctic_dual.py) + LibriSpeech.
EVAL_SETS = {
    "l2_val": "data/manifest_val_dual.jsonl",
    "l2_test": "data/manifest_test_dual.jsonl",
    "ls_dev": "data/manifest_librispeech_dev_clean.jsonl",
    "ls_test": "data/manifest_librispeech_test_clean.jsonl",
}
TRAIN_SETS = {
    "l2_train": "data/manifest_train_dual.jsonl",
    "ls_replay": "data/manifest_librispeech_replay_1000.jsonl",
}


def patch_peft_torchao():
    """Colab ships torchao 0.10, which peft rejects with an ImportError while creating LoRA
    layers. We never use torchao quantisation, so make peft treat it as unavailable."""
    import peft.import_utils as iu
    try:
        iu.is_torchao_available()
        return
    except ImportError:
        pass
    import peft.tuners.lora.torchao as lora_torchao
    import peft.utils.quantization_utils as qu
    for mod in (iu, lora_torchao, qu):
        mod.is_torchao_available = lambda: False


def resolve_manifest(name_or_path: str) -> Path:
    rel = EVAL_SETS.get(name_or_path) or TRAIN_SETS.get(name_or_path) or name_or_path
    p = Path(rel)
    return p if p.is_absolute() else PROJECT_ROOT / p


def read_manifest(name_or_path: str, max_samples: int | None = None, seed: int = 18781):
    path = resolve_manifest(name_or_path)
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if max_samples and max_samples < len(items):
        rng = np.random.default_rng(seed)
        idx = sorted(rng.choice(len(items), size=max_samples, replace=False))
        items = [items[i] for i in idx]
    return items


def load_audio(rel_path: str) -> np.ndarray:
    """Load mono float32 audio at 16 kHz (resamples only if a file is not 16 kHz)."""
    path = Path(rel_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return audio


def make_normalizer(tokenizer):
    """Whisper's EnglishTextNormalizer (standard for English WER in the Whisper paper):
    lowercases, strips punctuation, and unifies numbers, British/American spellings and
    contractions so that formatting differences are not counted as recognition errors."""
    return tokenizer.normalize


def edit_ops(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """Minimum word edit distance; returns (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    # dp[j] = (cost, S, D, I) for ref[:i], hyp[:j]
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        r = ref[i - 1]
        for j in range(1, m + 1):
            c, s, d, ins = prev[j - 1]
            best = (c, s, d, ins) if r == hyp[j - 1] else (c + 1, s + 1, d, ins)
            c, s, d, ins = prev[j]
            if c + 1 < best[0]:
                best = (c + 1, s, d + 1, ins)
            c, s, d, ins = cur[j - 1]
            if c + 1 < best[0]:
                best = (c + 1, s, d, ins + 1)
            cur[j] = best
        prev = cur
    _, s, d, ins = prev[m]
    return s, d, ins


def utterance_stats(ref_norm: str, hyp_norm: str) -> dict:
    r, h = ref_norm.split(), hyp_norm.split()
    s, d, i = edit_ops(r, h)
    return {"words": len(r), "sub": s, "del": d, "ins": i, "errors": s + d + i}


def corpus_wer(stats: list[dict], n_boot: int = 1000, seed: int = 18781) -> dict:
    """Corpus-level WER (sum errors / sum words) with utterance-level bootstrap 95% CI."""
    errs = np.array([x["errors"] for x in stats], dtype=np.float64)
    words = np.array([x["words"] for x in stats], dtype=np.float64)
    total_w = words.sum()
    out = {
        "wer": float(errs.sum() / max(total_w, 1)) * 100,
        "words": int(total_w),
        "sub": int(sum(x["sub"] for x in stats)),
        "del": int(sum(x["del"] for x in stats)),
        "ins": int(sum(x["ins"] for x in stats)),
    }
    if n_boot and len(stats) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(stats), size=(n_boot, len(stats)))
        boot = errs[idx].sum(1) / np.maximum(words[idx].sum(1), 1) * 100
        out["ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return out
