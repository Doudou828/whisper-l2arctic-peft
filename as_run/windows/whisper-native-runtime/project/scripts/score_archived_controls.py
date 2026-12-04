"""Select archived encoder-LoRA controls on matched L4 development predictions."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SPLITS = ("l2_val", "ls_dev")
BASE = "baseline_whisper-small"


def read_predictions(run, split):
    filename = RESULTS / run / f"{split}.hyp.jsonl"
    rows = {}
    for line in filename.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError(f"Duplicate ID in {filename}: {row['id']}")
        words = len(row["ref_norm"].split())
        if words != row["words"] or row["errors"] < 0:
            raise ValueError(f"Invalid counts in {filename}: {row['id']}")
        rows[row["id"]] = row
    return rows


def score(run, references):
    result = {"run": run}
    for split, reference in references.items():
        rows = read_predictions(run, split)
        if rows.keys() != reference.keys() or any(
            row["ref_norm"] != reference[key]["ref_norm"] for key, row in rows.items()
        ):
            raise ValueError(f"Unmatched IDs or reference transcripts: {run} {split}")
        words = sum(row["words"] for row in rows.values())
        errors = sum(row["errors"] for row in rows.values())
        result[f"{split}_wer"] = 100 * errors / words
    return result


def main():
    references = {split: read_predictions(BASE, split) for split in SPLITS}
    if [len(references[s]) for s in SPLITS] != [1007, 2703]:
        raise ValueError("Unexpected L4 development cohort sizes")
    controls = sorted(folder.name for folder in RESULTS.glob("lora_enc_*") if folder.is_dir())
    if not controls:
        raise FileNotFoundError("No archived encoder-LoRA predictions")
    scores = [score(run, references) for run in [BASE, *controls]]
    base = scores[0]
    for row in scores:
        row["source_delta_pp"] = row["ls_dev_wer"] - base["ls_dev_wer"]
        row["target_gain_pp"] = base["l2_val_wer"] - row["l2_val_wer"]
    out = RESULTS / "archived_encoder_controls"
    out.mkdir(exist_ok=True)
    with (out / "all_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    winners = []
    for budget in (0.10, 0.25, 0.50):
        eligible = [row for row in scores if row["source_delta_pp"] <= budget]
        best = min(eligible, key=lambda row: (row["l2_val_wer"], row["source_delta_pp"]))
        winners.append(dict(budget_pp=budget, eligible_including_base=len(eligible), **best))
    summary = dict(protocol="Archived encoder controls, L4, dev-clean only",
                   recordings={s: len(r) for s, r in references.items()}, winners=winners)
    (out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
