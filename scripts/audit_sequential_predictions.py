"""Audit raw transcripts and independent word edit distances for fixed four-method rankings."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sequential-method-ranking-18781"
POOLED = ROOT / "runs/data_efficiency_18781"
METHODS = ("lora","sft","adapter","prompt")
STEMS = {"l2_val_dual":"val_dual", "l2_test_dual":"test_dual", "libri_dev_clean":"librispeech_dev_clean",
         "libri_dev_other":"librispeech_dev_other", "libri_test_clean":"librispeech_test_clean", "libri_test_other":"librispeech_test_other"}
COUNT_KEYS = ("hits","substitutions","deletions","insertions")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


@lru_cache(maxsize=100000)
def minimum_edits(reference, hypothesis):
    """Word-level Levenshtein distance; trim exact prefix and suffix before the DP."""
    if reference == hypothesis:
        return 0
    a,b = reference.split(), hypothesis.split()
    start=0
    while start < min(len(a),len(b)) and a[start] == b[start]:
        start+=1
    a,b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a.pop()
        b.pop()
    if len(a) < len(b):
        a,b=b,a
    prev=list(range(len(b)+1))
    for i,left in enumerate(a,1):
        cur=[i]
        for j,right in enumerate(b,1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+int(left!=right)))
        prev=cur
    return prev[-1]


def audit_predictions(folder, summary, ds, refs, normalize):
    path=folder/f"{ds}.predictions.jsonl"
    failures=Counter()
    example_failures=[]
    ids=set()
    errors=words=rows=0
    sha=hashlib.sha256()
    for line in path.open("rb"):
        sha.update(line)
        row=json.loads(line)
        key=row["id"]
        norm_ref=normalize(row["reference"])
        norm_hyp=normalize(row["hypothesis"])
        n, hyp_n = len(norm_ref.split()),len(norm_hyp.split())
        h,s,d,ins=(row[k] for k in COUNT_KEYS)
        edits=minimum_edits(norm_ref,norm_hyp)
        mismatches=[]
        if key in ids or refs[ds].get(key) != row["reference"]: mismatches.append("id_or_raw_reference")
        if row["reference_normalized"]!=norm_ref: mismatches.append("normalized_reference")
        if row["hypothesis_normalized"]!=norm_hyp: mismatches.append("normalized_hypothesis")
        if s+d+ins!=edits: mismatches.append("minimum_word_edits")
        if h+s+d!=n or h+s+ins!=hyp_n or min(h,s,d,ins)<0: mismatches.append("edit_count_identity")
        if mismatches:
            failures.update(mismatches)
            failures["rows_with_a_mismatch"]+=1
            if len(example_failures)<5: example_failures.append({"id":key,"fields":mismatches})
        ids.add(key); words+=n; errors+=edits; rows+=1
    if ids != refs[ds].keys(): failures["id_set"]+=1
    m=summary["datasets"][ds]
    wer=100*errors/words
    if m["utterances"]!=rows or m["reference_words"]!=words or not math.isclose(m["wer_percent"],wer,rel_tol=0,abs_tol=1e-10):
        failures["corpus_totals"]+=1
    return {"recording_rows":rows,"unique_recordings":len(ids),"reference_words":words,"independent_word_errors":errors,
            "independent_wer_percent":wer,"prediction_sha256":sha.hexdigest(),
            "mismatch_counts":dict(failures),"mismatch_examples":example_failures}


def current_paths():
    folders=set(OUT.glob("*_stage*_*"))
    folders={p.resolve() for p in folders if p.is_dir()}
    for part in ("dev","test"):
        for key in ("base","lora_100","sft_100","bottleneck_100","prompt_100"):
            folders.add((POOLED/f"{part}_{key}").resolve())
    registry=OUT/"evaluation_paths.json"
    logical={}
    if registry.exists():
        paths=read(registry)
        for part,value in paths["base"].items(): logical[f"base/{part}"]=ROOT/value
        for method,p in paths["pooled"].items():
            for part,value in p.items(): logical[f"pooled/{method}/{part}"]=ROOT/value
        for method,stages in paths["sequential"].items():
            for stage,p in stages.items():
                for part,value in p.items(): logical[f"sequential/{method}/{stage}/{part}"]=ROOT/value
        folders.update(p.resolve() for p in logical.values())
    return folders,logical


def report(cache,logical,done):
    if done:
        targets={p.resolve() for p in logical.values()}
    else:
        targets=set(cache)
    checks={p.relative_to(ROOT).as_posix():cache[p] for p in sorted(targets)}
    prior_paths={p.resolve() for key,p in logical.items() if not key.startswith("sequential/")}
    sequential_paths={p.resolve() for key,p in logical.items() if key.startswith("sequential/")}
    sequential_paths.update(p for p in targets if p.is_relative_to(OUT) and "_stage" in p.name)
    new={p:r for p,r in checks.items() if (ROOT/p) in sequential_paths-prior_paths}
    def totals(section):
        data=[v for m in section.values() for v in m["datasets"].values()]
        counts=Counter()
        for v in data: counts.update(v["mismatch_counts"])
        return {"distinct_evaluation_folders":len(section),"dataset_decodes":len(data),"raw_prediction_rows":sum(x["recording_rows"] for x in data),
                "recording_rows_with_mismatch":counts["rows_with_a_mismatch"],"mismatch_counts":dict(counts)}
    return {"status":"complete" if done else "in_progress","audit":"Canonical raw references and IDs, independent Whisper English normalization of raw reference and hypothesis, independent word-level Levenshtein dynamic programming, edit-count identities, and reconstructed corpus WER. Alternate optimal S/D/I alignments can have the same edit distance.",
            "logical_method_stage_split_entries":len(logical),"all_distinct_evaluations":totals(checks),
            "new_distinct_sequential_evaluations":totals(new),"evaluations":checks}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch",action="store_true",help="Wait for all sequential deployments and reuse completed folder audits.")
    ap.add_argument("--output",type=Path,help="Optional independent JSON audit file.")
    args=ap.parse_args()
    normalizer_path=ROOT/"models/whisper-small/normalizer.json"
    norm=EnglishTextNormalizer(read(normalizer_path))
    normalize=lru_cache(maxsize=100000)(lambda raw:norm(raw).strip())
    refs={}
    for ds,stem in STEMS.items():
        p=ROOT/"data"/f"manifest_{stem}.jsonl"
        with p.open(encoding="utf-8") as h:
            entries=[json.loads(line) for line in h]
        refs[ds]={x["id"]:x["text"] for x in entries}
        if len(refs[ds])!=len(entries): raise ValueError(f"Duplicate manifest IDs: {p}")
    cache={}
    while True:
        folders,logical=current_paths()
        fresh=False
        for p in sorted(folders):
            summary_file=p/"summary.json"
            if p in cache or not summary_file.is_file(): continue
            s=read(summary_file)
            if s["status"]!="complete":continue
            if s["protocol"]["normalizer"]!="english" or s["protocol"]["model_sha256"].get("normalizer.json")!=digest(normalizer_path):
                raise ValueError(f"Unmatched normalizer: {p}")
            datasets={ds:audit_predictions(p,s,ds,refs,normalize) for ds in s["datasets"]}
            cache[p]={"summary_sha256":digest(summary_file),"datasets":datasets}
            fresh=True
        done=len(logical)==34 and all(p.resolve() in cache for p in logical.values())
        if done:
            for p in {f.resolve() for f in logical.values()}:
                c=cache[p]
                if digest(p/"summary.json")!=c["summary_sha256"] or any(
                      digest(p/f"{ds}.predictions.jsonl")!=v["prediction_sha256"] for ds,v in c["datasets"].items()):
                    raise ValueError(f"Final file changed after independent audit: {p}")
        if fresh or done or not args.watch:
            result=report(cache,logical,done)
            if args.output:
                args.output.parent.mkdir(exist_ok=True,parents=True)
                temp=args.output.with_suffix(".tmp")
                temp.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
                temp.replace(args.output)
            print(result["status"],result["all_distinct_evaluations"],"new",result["new_distinct_sequential_evaluations"],flush=True)
            if result["all_distinct_evaluations"]["mismatch_counts"]:
                raise SystemExit("Independent WER audit found a mismatch")
        if done or not args.watch:return
        time.sleep(45)

if __name__=="__main__":
    main()
