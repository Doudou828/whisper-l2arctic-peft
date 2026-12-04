"""Compare archived 100% pooled and base predictions to their common-runtime repeats."""
import argparse
import json
from pathlib import Path

from sequential_deployments import OUT, POOLED, ROOT, read, save


def predictions(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in records:
                raise ValueError(f"Duplicate {row['id']} in {path}")
            records[row["id"]] = row
    return records


def compare(registry):
    paths = read(registry)
    labels = {"base": "base", "lora": "lora_100", "adapter": "bottleneck_100",
              "prompt": "prompt_100", "sft": "sft_100"}
    results = []
    for method, archived_name in labels.items():
        for split in ("dev", "test"):
            original = POOLED / f"{split}_{archived_name}"
            entry = paths["base"] if method == "base" else paths["pooled"][method]
            common = ROOT / entry[split]
            if common.resolve() == original.resolve():
                raise ValueError(f"{common} refers to its own historical comparator")
            old, new = read(original / "summary.json"), read(common / "summary.json")
            if (old["status"] != "complete" or new["status"] != "complete"
                    or old["protocol"]["manifests"] != new["protocol"]["manifests"]
                    or set(old["datasets"]) != set(new["datasets"])):
                raise ValueError(f"Unmatched histories for {method} {split}")
            for dataset in old["datasets"]:
                filename = f"{dataset}.predictions.jsonl"
                a, b = predictions(original / filename), predictions(common / filename)
                if a.keys() != b.keys() or any(a[i]["reference_normalized"] != b[i]["reference_normalized"] for i in a):
                    raise ValueError(f"Unmatched reference recordings for {method} {dataset}")
                old_wer, new_wer = [s["datasets"][dataset]["wer_percent"] for s in (old, new)]
                results.append(dict(condition=method, split=split, dataset=dataset, rows=len(a),
                                    normalized_hypotheses_changed=sum(a[i]["hypothesis_normalized"] != b[i]["hypothesis_normalized"] for i in a),
                                    original_wer_percent=old_wer, common_runtime_wer_percent=new_wer, delta_pp=new_wer-old_wer))
    return dict(complete=len(results)==30, dataset_decodes=len(results), paired_predictions=sum(r["rows"] for r in results),
                normalized_hypotheses_changed=sum(r["normalized_hypotheses_changed"] for r in results), comparisons=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=OUT / "evaluation_paths.json")
    parser.add_argument("--out", type=Path, default=OUT / "archived_pooled_redecode_audit.json")
    args = parser.parse_args()
    result = compare(args.registry)
    save(args.out, result)
    print(f"{result['paired_predictions']} paired predictions over {result['dataset_decodes']} dataset decodes.")
