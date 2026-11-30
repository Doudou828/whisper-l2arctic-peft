"""Paired prompt bootstrap for the full-fine-tuning and LoRA ranking across fixed data fractions."""
import argparse
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/data_efficiency_18781"
FRACTIONS = (10, 30, 100)


def counts(row):
    sub, delete, insert = (row[k] for k in ("substitutions", "deletions", "insertions"))
    return sub + delete + insert, row["hits"] + sub + delete


def summarize(values, observed):
    lo, hi = np.quantile(values, [.025, .975])
    return {"observed_pp":float(observed),"paired_ci95_pp":[float(lo),float(hi)]}


def main(portion):
    dataset = "l2_val_dual" if portion=="dev" else "l2_test_dual"
    canonical = None
    errors = []
    for pct in FRACTIONS:
        counts_per_method = []
        for method in ("sft","lora"):
            file = OUT/f"{portion}_{method}_{pct:03d}"/f"{dataset}.predictions.jsonl"
            records = [json.loads(s) for s in file.read_text().splitlines()]
            ids = [r["id"] for r in records]
            if len(set(ids))!=len(ids) or len(ids)!=(1007 if portion=="dev" else 1011):
                raise ValueError(f"Incomplete paired inputs at {file}")
            rows = sorted(records,key=lambda r:r["id"])
            key = [(r["id"],r["reference_normalized"],counts(r)[1]) for r in rows]
            if canonical is None:
                canonical = key
                prompt,indices = np.unique([row[0].split("_",1)[1] for row in canonical],return_inverse=True)
                words = np.bincount(indices,weights=[row[2] for row in canonical])
            if key!=canonical:
                raise ValueError(f"Unpaired IDs/references at {file}")
            counts_per_method.append(np.bincount(indices,weights=[counts(r)[0] for r in rows]))
        errors.append(counts_per_method[0]-counts_per_method[1])
    draws = np.random.default_rng(18781).integers(len(prompt),size=(5000,len(prompt)))
    denominators = words[draws].sum(axis=1)
    differences = np.array([100*row[draws].sum(axis=1)/denominators for row in errors])
    observed = np.array([100*row.sum()/words.sum() for row in errors])
    receipt = {"dataset":dataset,"seed":18781,"resamples":len(draws),"prompt_clusters":len(prompt),
               "method":"Draw entire ARCTIC prompts with replacement, pairing all methods and fractions. Sum edit counts and divide by the resampled reference-word total. Uncertainty is conditional on the fixed speakers and one training seed.",
               "sft_minus_joint_lora_wer_pp":{}, "change_in_gap_100_minus_10":summarize(differences[-1]-differences[0],observed[-1]-observed[0])}
    for i,pct in enumerate(FRACTIONS):
        receipt["sft_minus_joint_lora_wer_pp"][pct]=summarize(differences[i],observed[i])
    dest=OUT/f"data_amount_interaction_{portion}.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portion",choices=("dev","test"))
    main(parser.parse_args().portion)

