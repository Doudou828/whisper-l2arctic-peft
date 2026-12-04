"""Verify locked-policy predictions and compute paired cluster-bootstrap WER differences."""
from collections import defaultdict
from pathlib import Path
import json
import math
import sys

import numpy as np

from run_fixed_confirmation import ROOT, PILOT, OUT, DATA, POLICIES, SEEDS
from scripts.run_joint_pilot import read_json, write_json, sha256

NAMES = ["base", "global", "grouped"]
BOOT_SEED = 18781
BOOT_DRAWS = 5000
BUDGET = 0.25
CONTRASTS = [("grouped", "global"), ("global", "base"), ("grouped", "base")]

def records(path):
    index = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip(): continue
            item = json.loads(line)
            if item["id"] in index:
                raise ValueError(f"Duplicate recording in {path}: {item['id']}")
            index[item["id"]] = item
    return index

def dataset_statistics(dataset, manifest, paths, contrasts=CONTRASTS):
    names = list(paths)
    truth = records(manifest)
    indexes = {name: records(path / f"{dataset}.predictions.jsonl") for name, path in paths.items()}
    is_l2 = dataset.startswith("l2_")
    errors_by_cluster = defaultdict(lambda: np.zeros(len(names) + 1, dtype=np.int64))
    speakers = defaultdict(lambda: np.zeros(len(names) + 1, dtype=np.int64))
    ids = sorted(truth)
    for name, index in indexes.items():
        if set(index) != truth.keys():
            raise ValueError(f"{dataset}/{name}: different or incomplete recording IDs")
    for identifier in ids:
        rows = [indexes[name][identifier] for name in names]
        ref = rows[0]["reference_normalized"]
        reference_words = len(ref.split())
        speaker = str(truth[identifier]["speaker_id"])
        for r in rows:
            if r["reference_normalized"] != ref or r["reference"] != truth[identifier]["text"] or r["audio"] != truth[identifier]["audio"] or str(r["speaker_id"]) != speaker:
                raise ValueError(f"Mismatched reference {dataset}/{identifier}")
            if r["hits"] + r["deletions"] + r["substitutions"] != reference_words:
                raise ValueError(f"Word-count mismatch {dataset}/{identifier}")
        errs = [r["deletions"] + r["substitutions"] + r["insertions"] for r in rows]
        cluster = identifier.split("_", 1)[1] if is_l2 else speaker
        row = np.array([reference_words, *errs])
        errors_by_cluster[cluster] += row
        if is_l2:
            speakers[speaker] += row
    clusters = np.asarray([errors_by_cluster[k] for k in sorted(errors_by_cluster)])
    total = clusters.sum(axis=0)
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(clusters), (BOOT_DRAWS, len(clusters)))
    sampled = clusters[draws].sum(axis=1)
    stats = {"recordings": len(ids), "reference_words": int(total[0]), "cluster_unit": "prompt" if is_l2 else "speaker",
             "cluster_count": len(clusters), "wer_percent": {}, "word_errors": {}, "contrasts": {}}
    for j, name in enumerate(names, 1):
        wer = 100 * total[j] / total[0]
        metrics = read_json(paths[name] / f"{dataset}.metrics.json")
        if not math.isclose(wer, metrics["wer_percent"], abs_tol=1e-10) or total[0] != metrics["reference_words"] or metrics["utterances"] != len(ids):
            raise ValueError(f"WER, word or recording count mismatch {dataset}/{name}")
        stats["wer_percent"][name] = float(wer)
        stats["word_errors"][name] = int(total[j])
    for name, ref_name in contrasts:
        i = 1 + names.index(name)
        j = 1 + names.index(ref_name)
        error_diff = int(total[i] - total[j])
        diff = 100 * error_diff / total[0]
        sampled_diff = 100 * (sampled[:, i] - sampled[:, j]) / sampled[:, 0]
        stats["contrasts"][f"{name}_minus_{ref_name}"] = {
            "word_error_difference": error_diff, "wer_difference_pp": float(diff),
            "percentile_ci95_pp": [float(x) for x in np.percentile(sampled_diff, (2.5, 97.5))],
        }
    if is_l2:
        stats["per_speaker_wer_percent"] = {
            speaker: {name: float(100 * a[i] / a[0]) for i, name in enumerate(names, 1)}
            for speaker, a in sorted(speakers.items())
        }
    else:
        stats["source_budget_overrun_pp"] = {
            name: max(0.0, stats["contrasts"][name + "_minus_base"]["wer_difference_pp"] - BUDGET)
            for name in names if name != "base" and name + "_minus_base" in stats["contrasts"]}
    return stats

def main():
    registry = read_json(OUT / "evaluation_paths.json")
    frozen = read_json(OUT / "frozen_protocol.json")
    result = {"status": "complete", "protocol": frozen, "bootstrap_seed": BOOT_SEED, "bootstrap_draws": BOOT_DRAWS,
              "bootstrap_interval": "Paired percentile 95% CI; prompts on L2, speakers on LibriSpeech. Inference conditions on the fitted seed and the observed L2 speakers; seed 18781 development also conditions on tuning scale selection.",
              "training": {}, "splits": {}}
    for seed in SEEDS:
        p = PILOT if seed == 18781 else OUT / str(seed)
        stamp = read_json(p / "checkpoint.json")
        ckpt = p / stamp["attempt"]
        summary = read_json(ckpt / "train_summary.json")
        for entry,digest in stamp["hashes"].items():
            assert sha256(ckpt / "best" / entry) == digest
        training = read_json(p / "pilot_config.json")
        cfg = read_json(ckpt / "config.json")
        assert cfg["seed"] == seed and training["seed"] == seed and summary["trainable_params"] == 7077888
        result["training"][str(seed)] = {"checkpoint": str((ckpt / "best").relative_to(ROOT)), "best_step": stamp["best_step"],
            "steps_run": summary["steps_run"], "train_time_sec": summary["train_time_sec"], "peak_gpu_mem_gib": summary["peak_gpu_mem_gb"],
            "best_adapter_sha256": stamp["hashes"]["adapter_model.safetensors"], "best_adapter_bytes": (ckpt / "best" / "adapter_model.safetensors").stat().st_size,
            "last_adapter_sha256": sha256(ckpt / "last/adapter_model.safetensors")}
    for split in DATA:
        result["splits"][split] = {}
        for seed in SEEDS:
            folders = {"base": ROOT / registry[split]["base"], **{name: ROOT / d for name, d in registry[split]["seeds"][str(seed)].items()}}
            per_dataset = {}
            for dataset, (n, stem) in DATA[split].items():
                stats = dataset_statistics(dataset, ROOT / "data" / f"manifest_{stem}.jsonl", folders)
                assert stats["recordings"] == n
                per_dataset[dataset] = stats
            result["splits"][split][str(seed)] = per_dataset
    write_json(OUT / "confirmation_results.json", result)
    export_csv(result)

def export_csv(result):
    import csv
    target = OUT / "confirmation_scores.csv"
    fields = ["split", "seed", "selected_step", "dataset", "recordings", "reference_words", "base_wer", "global_wer", "grouped_wer", "global_minus_base_pp", "grouped_minus_base_pp", "grouped_minus_global_pp", "paired_ci95_low_pp", "paired_ci95_high_pp", "global_source_budget_overrun_pp", "grouped_source_budget_overrun_pp"]
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        for split, seeds in result["splits"].items():
            for seed, datasets in seeds.items():
                for name, a in datasets.items():
                    c = a["contrasts"]
                    grouped = c["grouped_minus_global"]
                    ob = a.get("source_budget_overrun_pp", {})
                    writer.writerow([split, seed, result["training"][seed]["best_step"], name, a["recordings"], a["reference_words"],
                                     *[a["wer_percent"][p] for p in NAMES],
                                     c["global_minus_base"]["wer_difference_pp"], c["grouped_minus_base"]["wer_difference_pp"],
                                     grouped["wer_difference_pp"], *grouped["percentile_ci95_pp"], ob.get("global", ""), ob.get("grouped", "")])
    tmp.replace(target)

if __name__ == "__main__":
    main()
