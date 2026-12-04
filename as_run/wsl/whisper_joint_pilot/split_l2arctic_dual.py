#!/usr/bin/env python3
"""
Dual-Disjoint Dataset Partitioning Script for L2-ARCTIC (Seed: 18781)
Project: Parameter-efficient adaptation of Whisper to accented speech with continual learning.

Methodology:
- Speaker-Disjoint: 12 Train speakers, 6 Val speakers, 6 Test speakers (balanced by accent & gender).
- Sentence/Prompt-Disjoint: 70% Train prompts, 15% Val prompts, 15% Test prompts,
  stratified across CMU ARCTIC Set A (593 prompts) and Set B (539 prompts) for phonetic balance.
- Produces:
  1. manifest_train_dual.jsonl (Train speakers x Train prompts, ~9.35 hrs)
  2. manifest_val_dual.jsonl (Val speakers x Val prompts, ~1.02 hrs, Unseen Speaker & Unseen Prompt)
  3. manifest_test_dual.jsonl (Test speakers x Test prompts, ~1.02 hrs, Strict Dual-Disjoint)
  4. manifest_test_seen_prompts.jsonl (Test speakers x Train prompts, ~4.70 hrs, for Text Ablation)
"""

import json
import random
from pathlib import Path

RANDOM_SEED = 18781
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROMPT_FILE = PROJECT_ROOT / "l2arctic_release_v5.0" / "PROMPTS"


def partition_prompts(seed=RANDOM_SEED):
    """
    Stratify 1,132 CMU ARCTIC prompts into 70% Train, 15% Val, 15% Test
    independently for Set A (593 prompts) and Set B (539 prompts).
    """
    prompts_a = []
    prompts_b = []

    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pid = line.split()[1]
            if pid.startswith("arctic_a"):
                prompts_a.append(pid)
            elif pid.startswith("arctic_b"):
                prompts_b.append(pid)

    random.seed(seed)
    shuffled_a = list(prompts_a)
    shuffled_b = list(prompts_b)
    random.shuffle(shuffled_a)
    random.shuffle(shuffled_b)

    # 70% Train, 15% Val, 15% Test
    n_a_train = int(len(prompts_a) * 0.70)  # 415
    n_a_val = int(len(prompts_a) * 0.15)    # 88
    # remaining 90 to test

    n_b_train = int(len(prompts_b) * 0.70)  # 377
    n_b_val = int(len(prompts_b) * 0.15)    # 80
    # remaining 82 to test

    train_p = set(shuffled_a[:n_a_train] + shuffled_b[:n_b_train])
    val_p = set(shuffled_a[n_a_train:n_a_train + n_a_val] + shuffled_b[n_b_train:n_b_train + n_b_val])
    test_p = set(shuffled_a[n_a_train + n_a_val:] + shuffled_b[n_b_train + n_b_val:])

    assert len(train_p & val_p) == 0
    assert len(train_p & test_p) == 0
    assert len(val_p & test_p) == 0
    assert len(train_p | val_p | test_p) == 1132

    return train_p, val_p, test_p


def generate_dual_manifests():
    train_prompts, val_prompts, test_prompts = partition_prompts()

    # Load existing speaker-disjoint manifests
    with open(DATA_DIR / "manifest_train.jsonl", "r", encoding="utf-8") as f:
        orig_train = [json.loads(line) for line in f]
    with open(DATA_DIR / "manifest_val.jsonl", "r", encoding="utf-8") as f:
        orig_val = [json.loads(line) for line in f]
    with open(DATA_DIR / "manifest_test.jsonl", "r", encoding="utf-8") as f:
        orig_test = [json.loads(line) for line in f]

    # 1. Dual-Disjoint Training Set (12 Train speakers x 792 Train prompts)
    dual_train = [x for x in orig_train if Path(x["audio"]).stem in train_prompts]

    # 2. Dual-Disjoint Validation Set (6 Val speakers x 168 Val prompts)
    dual_val = [x for x in orig_val if Path(x["audio"]).stem in val_prompts]

    # 3. Strict Dual-Disjoint Test Set (6 Test speakers x 172 Test prompts)
    dual_test = [x for x in orig_test if Path(x["audio"]).stem in test_prompts]

    # 4. Seen-Prompt Control Test Set (6 Test speakers x 792 Train prompts)
    test_seen_prompts = [x for x in orig_test if Path(x["audio"]).stem in train_prompts]

    outputs = {
        "manifest_train_dual.jsonl": dual_train,
        "manifest_val_dual.jsonl": dual_val,
        "manifest_test_dual.jsonl": dual_test,
        "manifest_test_seen_prompts.jsonl": test_seen_prompts,
    }

    summary = {
        "seed": RANDOM_SEED,
        "split_ratio": "70:15:15 (Phonetically Stratified across Set A & Set B)",
        "prompt_counts": {
            "train_prompts": len(train_prompts),
            "val_prompts": len(val_prompts),
            "test_prompts": len(test_prompts),
            "total_prompts": len(train_prompts) + len(val_prompts) + len(test_prompts)
        },
        "datasets": {}
    }

    for filename, items in outputs.items():
        out_path = DATA_DIR / filename
        total_dur = sum(x["duration"] for x in items)
        with open(out_path, "w", encoding="utf-8") as f_out:
            for item in items:
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary["datasets"][filename] = {
            "utterances": len(items),
            "duration_hours": round(total_dur / 3600.0, 2),
            "duration_seconds": round(total_dur, 1)
        }
        print(f"[{filename}] {len(items)} utts ({total_dur/3600.0:.2f} hrs) -> {out_path}")

    with open(DATA_DIR / "dual_disjoint_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n✓ Dual-Disjoint manifests and summary generated successfully!")


if __name__ == "__main__":
    generate_dual_manifests()
