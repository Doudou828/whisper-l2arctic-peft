"""CPU audit of the held-out target-only comparison and the formal three-set evaluations."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from rapidfuzz.distance import Levenshtein
from importlib.metadata import distribution
import runpy
EnglishTextNormalizer = runpy.run_path(str(distribution("transformers").locate_file("transformers/models/whisper/english_normalizer.py")))["EnglishTextNormalizer"]

R = Path.cwd() / "whisper-native-runtime" / "project"
OUT = R / "runs/sequential-method-ranking-18781"
EARLY = OUT / "primary_target_readout/primary_target_readout.json"
MODELS = ("lora", "sft", "adapter", "prompt")
M = R / "data/manifest_test_dual.jsonl"
BASE_SHA = "8ff64c7899cae0f2c7b9558662e44cd9632eb4c55ba02dbac9c1a1e4008a67dd"
CACHE = Path(tempfile.gettempdir()) / "whisper18781-independent-target-primary.json"

def read(p):
    return json.loads(p.read_bytes())

def hashfile(p):
    with p.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()

def index(p):
    rows = [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
    data = {r["id"]:r for r in rows}
    assert len(data) == len(rows), (p, "duplicate ids")
    return data

def setup():
    assert hashfile(M) == BASE_SHA == read(R / "data/followup_18781/protocol.json")["canonical_sha256"]["test"]
    data = index(M)
    assert len(data) == 1011
    ids = sorted(data)
    normalizer = EnglishTextNormalizer(read(R / "models/whisper-small/normalizer.json"))
    ref = [normalizer(data[i]["text"]) for i in ids]
    words = np.array([len(s.split()) for s in ref], dtype=np.int64)
    assert words.sum() == 9027
    prompt = [i.split("_", 1)[1] for i in ids]
    names = sorted(set(prompt))
    pos = {v:k for k,v in enumerate(names)}
    cid = np.array([pos[p] for p in prompt], dtype=np.int64)
    speakers = Counter(data[i]["speaker_id"] for i in ids)
    assert len(speakers) == 6
    return (data,ids,normalizer,ref,words,names,cid,speakers)

def audit_set(folder, common, full):
    data,ids,norm,ref,words,names,cid,speakers = common
    name = "l2_test_dual"
    cfg = read(folder/"run_config.json")["protocol"]
    assert (cfg["num_beams"],cfg["max_new_tokens"],cfg["dtype"],cfg["batch_size"],cfg["device"],cfg["normalizer"],cfg["max_samples"]) == (1,424,"float16",32,"cuda","english",None)
    assert cfg["manifests"][name]["sha256"] == BASE_SHA
    if full:
        summary=read(folder/"summary.json")
        assert summary["status"]=="complete" and set(summary["datasets"])=={name,"libri_test_clean","libri_test_other"}
    file=folder/(name+".predictions.jsonl")
    recorded=index(file)
    assert recorded.keys()==data.keys()
    err=[];raw={}; terms=Counter()
    for k,i in enumerate(ids):
        row=recorded[i];source=data[i]
        assert (source["text"],source["audio"],source["speaker_id"],source["accent"])==(row["reference"],row["audio"],row["speaker_id"],row["accent"]), (i,"source mismatch")
        target=norm(row["hypothesis"])
        assert row["reference_normalized"]==ref[k] and row["hypothesis_normalized"]==target, (i,"normalization mismatch")
        w,h=ref[k].split(),target.split()
        actual=Levenshtein.distance(w,h)
        hit,s,d,ins=(row[key] for key in ("hits","substitutions","deletions","insertions"))
        assert min(hit,s,d,ins)>=0 and s+d+ins==actual and hit+s+d==len(w) and hit+s+ins==len(h), (i,"edits mismatch")
        for key in ("hits","substitutions","deletions","insertions"):terms[key]+=row[key]
        err.append(actual);raw[i]=(row["hypothesis"],target)
    metrics=read(folder/(name+".metrics.json"))
    assert metrics["utterances"]==len(ids) and metrics["reference_words"]==int(words.sum())
    assert all(terms[k]==metrics[k] for k in terms)
    assert abs(metrics["wer_percent"]-100*sum(err)/int(words.sum()))<1e-9
    if full:assert summary["datasets"][name]["wer_percent"]==metrics["wer_percent"]
    return np.array(err,dtype=np.int64),raw,dict(path=str(folder),errors=sum(err),wer=100*sum(err)/int(words.sum()),counts=dict(terms),prediction_sha256=hashfile(file))

def intervals(vectors, words, labels, cid):
    # Multiplicity weights are generated once for all conditions and contrasts.
    clusters=len(labels); draws=5000; rng=np.random.default_rng(18781)
    draws_by_prompt=np.zeros((draws,clusters),dtype=np.int64)
    sampled=rng.integers(clusters,size=(draws,clusters))
    for n in range(draws):draws_by_prompt[n]=np.bincount(sampled[n],minlength=clusters)
    def agg(x):
        counts=np.zeros(clusters,dtype=np.int64)
        np.add.at(counts,cid,x)
        return counts
    w=agg(words);den=draws_by_prompt@w
    def compare(x):
        c=agg(x);values=100*(draws_by_prompt@c)/den
        return dict(errors=int(x.sum()),pp=100*int(x.sum())/int(w.sum()),ci=np.quantile(values,[.025,.975]).tolist())
    out=[]
    for a,b in combinations(MODELS,2):
        p=vectors['pooled_'+a]-vectors['pooled_'+b]
        s=vectors[a+'_stage3']-vectors[b+'_stage3']
        out.append(dict(a=a,b=b,pooled=compare(p),sequential=compare(s),shift=compare(s-p),reversal=int(p.sum())*int(s.sum())<0))
    within={m:compare(vectors[m+'_stage3']-vectors['pooled_'+m]) for m in MODELS}
    return out,within

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true");ap.add_argument("--formal",action="store_true");ap.add_argument("--wait",action="store_true")
    opt=ap.parse_args();common=setup()
    data,ids,norm,refs,words,groups,cid,speakers=common
    print("Frozen target",len(ids),"recordings",int(words.sum()),"words",len(groups),"prompts",dict(speakers),flush=True)
    if opt.check:return
    def wait_until(fn):
        while not fn():
            if not opt.wait:raise FileNotFoundError("Required evaluations are incomplete")
            time.sleep(15)
    wait_until(EARLY.is_file)
    primary=read(EARLY)
    labels=[v for m in MODELS for v in ('pooled_'+m,m+'_stage3')]
    assert set(primary)==set(labels)
    raw={};vectors={};records={}
    for label in labels:
        v,raw[label],rec=audit_set(R/primary[label]['source'],common,False)
        assert (rec['errors'],len(ids),int(words.sum()))==(primary[label]['word_errors'],primary[label]['utterances'],primary[label]['words'])
        assert abs(rec['wer']-primary[label]['wer_percent'])<1e-11
        vectors[label]=v;records[label]=rec
    pairs,within=intervals(vectors,words,groups,cid)
    ranks={reg:sorted(MODELS,key=lambda m: (records[('pooled_'+m) if reg=='pooled' else (m+'_stage3')]['errors'],m)) for reg in ['pooled','sequential']}
    result=dict(scores=records,rank=ranks,pairs=pairs,within=within,speakers=dict(speakers),clusters=len(groups),words=int(words.sum()),seed=18781,draws=5000)
    CACHE.write_text(json.dumps(result,indent=2),encoding='utf8')
    print('PRIMARY',json.dumps(dict(scores={k:v['errors'] for k,v in records.items()},rank=ranks,pairs=pairs,within=within)),flush=True)
    if not opt.formal:return
    def formalpath(label):
        reg=read(OUT/'evaluation_paths.json')
        if label.startswith('pooled_'): path=reg['pooled'][label[7:]].get('test')
        else: path=reg['sequential'][label.split('_')[0]]['3'].get('test')
        return R/path if path else None
    completed=set();formal={}
    while len(completed)<len(labels):
        for label in labels:
            if label in completed:continue
            path=formalpath(label)
            if not path or not (path/'summary.json').is_file():continue
            summary=read(path/'summary.json')
            if set(summary.get('datasets',{}))!={'l2_test_dual','libri_test_clean','libri_test_other'}:continue
            vec,fr,rec=audit_set(path,common,True)
            changed_raw=sum(fr[i][0]!=raw[label][i][0] for i in ids)
            changed_norm=sum(fr[i][1]!=raw[label][i][1] for i in ids);changed_errors=int(np.count_nonzero(vec!=vectors[label]))
            formal[label]=dict(**rec,raw_mismatches=changed_raw,normalized_mismatches=changed_norm,utterance_error_mismatches=changed_errors)
            print('FORMAL',label,rec['errors'],changed_raw,changed_norm,changed_errors,flush=True)
            assert not(changed_raw or changed_norm or changed_errors),(label,formal[label])
            completed.add(label)
        if len(completed)<len(labels):
            if not opt.wait:raise FileNotFoundError("Pending formal three-dataset evaluations")
            time.sleep(20)
    fp=CACHE.with_name('whisper18781-independent-target-formal.json')
    fp.write_text(json.dumps(formal,indent=2),encoding='utf8')
    print('All eight formal target scores and all 8,088 raw hypotheses match.',flush=True)

if __name__=='__main__':main()
