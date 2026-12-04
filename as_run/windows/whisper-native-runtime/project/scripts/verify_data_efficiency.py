"""Independently audit the completed data-efficiency rankings and recording-level WERs."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/data_efficiency_18781"
SPLITS = {"dev":{"l2_val_dual":"val_dual","libri_dev_clean":"librispeech_dev_clean","libri_dev_other":"librispeech_dev_other"},
          "test":{"l2_test_dual":"test_dual","libri_test_clean":"librispeech_test_clean","libri_test_other":"librispeech_test_other"}}
METHODS={"lora":"adapter_sha256","bottleneck":"adapter_sha256","sft":"full_checkpoint_sha256","prompt":"soft_prompt_sha256"}


def load(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    published=load(OUT/"data_efficiency_results.json")
    require(published["status"]=="complete","Grid incomplete")
    cases={(r["method"],r["fraction_percent"]):r for r in published["measurements"]}
    require(len(cases)==12,"Missing methods or data amounts")
    checked={}
    checkpoint_by_label={}
    normal_refs={}
    total=0
    for part,subsets in SPLITS.items():
        base=load(OUT/f"{part}_base/summary.json")
        input_refs={s:{r["id"]:r["text"] for r in records(ROOT/f"data/manifest_{stem}.jsonl")} for s,stem in subsets.items()}
        for method,pct in [(None,None),*cases]:
            label="base" if not method else f"{method}_{pct:03d}"
            directory=OUT/f"{part}_{label}"
            summary=load(directory/"summary.json")
            protocol=summary["protocol"]
            require(summary["status"]=="complete" and set(summary["datasets"])==set(subsets),str(directory))
            for key,expected in {"model_sha256":base["protocol"]["model_sha256"],"max_new_tokens":424,
                                 "batch_size":32,"dtype":"float16","num_beams":1,"max_samples":None,
                                 "device":"cuda"}.items():
                require(protocol[key]==expected,f"{directory}: {key}")
            if method:
                fingerprints=protocol[METHODS[method]]
                require(bool(fingerprints),f"Missing weights fingerprint in {directory}")
                if label in checkpoint_by_label:
                    require(fingerprints==checkpoint_by_label[label],f"Different development/test weights for {label}")
                checkpoint_by_label[label]=fingerprints
            outputs={}
            for split,stem in subsets.items():
                p=directory/f"{split}.predictions.jsonl"
                rows=records(p)
                require(len(rows)==len(input_refs[split]) and {r["id"]:r["reference"] for r in rows}==input_refs[split],
                        f"Canonical references or identities differ in {p}")
                norms={r["id"]:r["reference_normalized"] for r in rows}
                if method:
                    require(norms==normal_refs[split],f"Normalized references differ in {p}")
                else:
                    normal_refs[split]=norms
                words=sum(r["hits"]+r["substitutions"]+r["deletions"] for r in rows)
                err=sum(r["substitutions"]+r["deletions"]+r["insertions"] for r in rows)
                wer=100*err/words
                reported=summary["datasets"][split]
                require(words==reported["reference_words"] and math.isclose(wer,reported["wer_percent"],abs_tol=1e-10),f"WER aggregate {p}")
                if method:
                    row=cases[method,pct][part]
                    require(math.isclose(wer,row["wer_percent"][split],abs_tol=1e-10),f"Published WER mismatch {p}")
                    require(math.isclose(wer-base["datasets"][split]["wer_percent"],row["delta_pp"][split],abs_tol=1e-10),f"Published delta mismatch {p}")
                outputs[split]={"rows":len(rows),"words":words,"errors":err,"wer_percent":wer,
                                "recording_predictions_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                total+=len(rows)
            checked[f"{part}_{label}"]=outputs
    for pct in (10,30,100):
        sizes=[r for (_,f),r in cases.items() if pct==f]
        def order(r):
            vals=r["dev"]["delta_pp"]
            return (r["dev"]["wer_percent"]["l2_val_dual"],max(vals["libri_dev_clean"],vals["libri_dev_other"]),r["method"])
        raw=sorted(sizes,key=order)
        feasible=[r["method"] for r in raw if all(r["dev"]["delta_pp"][s]<=.25+1e-10 for s in ("libri_dev_clean","libri_dev_other"))]
        selection=published["development_selection"][str(pct)]
        require(selection["all_methods_ranked_by_L2_dev"]==[r["method"] for r in raw] and selection["budget_eligible_rank"]==feasible and selection["selected"]==(feasible[0] if feasible else None),f"Ranking at {pct}%")
    receipt={"status":"verified","evaluations":len(checked),"corpus_scores":sum(map(len,checked.values())),
             "prediction_rows":total,"pairs_with_matching_dev_test_weights":len(checkpoint_by_label),"scores":checked}
    p=OUT/"verification.json"
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(p)
    print({k:v for k,v in receipt.items() if k!='scores'})


if __name__=="__main__":
    main()

