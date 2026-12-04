"""Quantify how generation-limit warnings contribute to the low-data prompt's test WER."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/data_efficiency_18781"
SPLITS = ("libri_test_clean","libri_test_other")


def read_predictions(label, split):
    path=OUT / f"test_{label}" / f"{split}.predictions.jsonl"
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    by_id={row["id"]:row for row in rows}
    if len(rows)!=len(by_id):
        raise ValueError(f"Duplicate recording in {path}")
    return by_id, hashlib.sha256(path.read_bytes()).hexdigest()


def errors(row):
    return row["substitutions"] + row["deletions"] + row["insertions"]


def main():
    base_summary=json.loads((OUT/"test_base/summary.json").read_text())
    prompt_summary=json.loads((OUT/"test_prompt_010/summary.json").read_text())
    result={"method":"20-token decoder soft prompt trained on 940 L2 recordings versus matched unadapted Whisper-small",
            "generation_limit":424,
            "warning_rule":"Unified evaluator flags a short-form decode that reaches the generation cap without EOS. It evaluates long-form audio independently with timestamps.",
            "denominator":"The signed net word-error increase across every recording on this split. The numerator sums signed increases on the IDs flagged by the prompt. Both WERs include every recording.","datasets":{}}
    for split in SPLITS:
        base,base_hash=read_predictions("base",split)
        prompt,prompt_hash=read_predictions("prompt_010",split)
        if base.keys()!=prompt.keys():
            raise ValueError("Mismatched recording IDs")
        marked=[]
        for key,row in prompt.items():
            reference=base[key]
            if row["reference_normalized"]!=reference["reference_normalized"]:
                raise ValueError(f"Reference changed for {key}")
            if row["generation_limit_reached"]:
                hyp=row["hypothesis_normalized"].split()
                marked.append({"id":key,"reference_words":row["hits"]+row["substitutions"]+row["deletions"],
                               "prompt_hypothesis_words":len(hyp),"prompt_unique_hypothesis_words":len(set(hyp)),
                               "base_cap_warning":reference["generation_limit_reached"],
                               "base_errors":errors(reference),"prompt_errors":errors(row),
                               "excess_errors":errors(row)-errors(reference)})
        base_n=sum(errors(r) for r in base.values())
        prompt_n=sum(errors(r) for r in prompt.values())
        reference_words=sum(r["hits"]+r["substitutions"]+r["deletions"] for r in base.values())
        for summary,n in ((base_summary,base_n),(prompt_summary,prompt_n)):
            m=summary["datasets"][split]
            if m["reference_words"]!=reference_words or abs(100*n/reference_words-m["wer_percent"])>1e-9:
                raise ValueError(f"Per-recording counts failed to reproduce {split} WER")
        excess=prompt_n-base_n
        cap_excess=sum(r["excess_errors"] for r in marked)
        result["datasets"][split]={"recordings":len(base),"reference_words":reference_words,
                                   "base_errors":base_n,"prompt_errors":prompt_n,"net_extra_errors":excess,
                                   "base_wer_percent":100*base_n/reference_words,"prompt_wer_percent":100*prompt_n/reference_words,
                                   "base_cap_warnings":sum(r["generation_limit_reached"] for r in base.values()),
                                   "prompt_cap_warnings":len(marked),"signed_excess_on_prompt_cap_flagged":cap_excess,
                                   "fraction_of_net_extra_errors":cap_excess/excess,
                                   "matched_base_predictions_sha256":base_hash,"prompt_predictions_sha256":prompt_hash,
                                   "prompt_flagged_recordings":marked}
    path=OUT/"generation_cap_diagnostic.json"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(path)


if __name__=="__main__":
    main()

