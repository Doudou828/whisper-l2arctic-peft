"""Pair the eight early target-only decodes with their formal three-corpus test evaluations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

PROJECT=Path(__file__).resolve().parent/"project"
OUT=PROJECT/"runs/sequential-method-ranking-18781"
EARLY=OUT/"primary_target_readout"
DATASET="l2_test_dual"
METHODS=("lora","adapter","sft","prompt")
COUNTS=("hits","substitutions","deletions","insertions")


def read(path):
    return json.loads(path.read_bytes())


def get(folder):
    name=folder/f"{DATASET}.predictions.jsonl"
    text=name.read_bytes()
    rows=[json.loads(line) for line in text.splitlines()]
    records={r["id"]:r for r in rows}
    if len(rows)!=1011 or len(records)!=len(rows):
        raise ValueError(f"Incomplete test recordings: {name}")
    summary=read(folder/"summary.json")
    if summary["status"]!="complete":
        raise ValueError(f"Unfinished test decode: {folder}")
    totals={field:sum(row[field] for row in rows) for field in COUNTS}
    words=totals["hits"]+totals["deletions"]+totals["substitutions"]
    errors=totals["substitutions"]+totals["deletions"]+totals["insertions"]
    metrics=summary["datasets"][DATASET]
    if words!=metrics["reference_words"] or not math.isclose(100*errors/words,metrics["wer_percent"],rel_tol=0,abs_tol=1e-10):
        raise ValueError(f"WER or denominator mismatch: {folder}")
    return records,summary["protocol"],errors,words,hashlib.sha256(text).hexdigest()


def compare():
    registry=read(OUT/"evaluation_paths.json")
    for method in METHODS:
        if not (registry["pooled"][method].get("test") and registry["sequential"][method]["3"].get("test")):
            return None
    primary=read(EARLY/"primary_target_readout.json")
    results=[]
    for method in METHODS:
        for label,formal in ((f"pooled_{method}",registry["pooled"][method]["test"]),
                             (f"{method}_stage3",registry["sequential"][method]["3"]["test"])):
            early=primary[label]["source"]
            a,ap,ae,aw,ad=get(PROJECT/early)
            b,bp,be,bw,bd=get(PROJECT/formal)
            if a.keys()!=b.keys() or aw!=bw or aw!=9027 or any(
                    any(a[i][f]!=b[i][f] for f in ("reference","reference_normalized")) for i in a):
                raise ValueError(f"Unmatched test IDs or references: {label}")
            fields=("model_sha256","adapter_sha256","soft_prompt_sha256","full_checkpoint_sha256",
                    "normalizer","device","dtype","batch_size","max_new_tokens","num_beams","decode_policy","seed")
            if any(ap.get(k)!=bp.get(k) for k in fields) or ap["manifests"][DATASET]!=bp["manifests"][DATASET]:
                raise ValueError(f"Unmatched inference protocol or checkpoint: {label}")
            if ae!=primary[label]["word_errors"]:
                raise ValueError(f"Early readout summary differs: {label}")
            different={k:sum(a[i][k]!=b[i][k] for i in a) for k in ("hypothesis","hypothesis_normalized","generation_limit_reached",*COUNTS)}
            results.append(dict(condition=label,recordings=len(a),reference_words=aw,early_word_errors=ae,formal_word_errors=be,
                                wer_difference_pp=100*(be-ae)/aw,recordings_different_by_field=different,
                                early_predictions_sha256=ad,formal_predictions_sha256=bd,early=early,formal=formal))
    return {"status":"complete","comparisons":results,"paired_recordings":sum(r["recordings"] for r in results),
            "recordings_different_by_field":{k:sum(r["recordings_different_by_field"][k] for r in results) for k in results[0]["recordings_different_by_field"]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while (result:=compare()) is None:
        if not args.watch:raise SystemExit("Waiting for the eight registered final test decodes.")
        time.sleep(30)
    target=OUT/"primary_vs_common_target_audit.json"
    temp=target.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");temp.replace(target)
    print(result["paired_recordings"],"paired rows",result["recordings_different_by_field"],flush=True)
