"""Validate and tabulate per-stage WER, retention and paired contrasts, using frozen manifests."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/proposal-sequence-18781"
GROUPS=[("Arabic","Hindi"),("Korean","Mandarin"),("Spanish","Vietnamese")]
SPLITS={"dev":["l2_val_dual","libri_dev_clean","libri_dev_other"],
        "test":["l2_test_dual","libri_test_clean","libri_test_other"]}


def read_predictions(path,ds):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    summary=json.loads((path/"summary.json").read_text())
    assert summary["status"]=="complete"
    spec=summary["protocol"]
    assert spec["batch_size"]==32 and spec["max_new_tokens"]==440 and spec["dtype"]=="float16"
    rows=[json.loads(l) for l in (path/f"{ds}.predictions.jsonl").read_text().splitlines()]
    assert len(rows)==summary["datasets"][ds]["utterances"]
    array={}
    for row in rows:
        e=row["deletions"]+row["substitutions"]+row["insertions"]
        n=row["hits"]+row["deletions"]+row["substitutions"]
        array[row["id"]]=(e,n,row["reference_normalized"],row["speaker_id"],row["accent"])
    assert len(array)==len(rows)
    assert abs(wer(array)-summary["datasets"][ds]["wer_percent"])<1e-9
    return array


def wer(rows):
    return 100*sum(v[0] for v in rows.values())/sum(v[1] for v in rows.values())


def paired(a,b,ds):
    assert a.keys()==b.keys()
    clusters={}
    for uid,ra in a.items():
        rb=b[uid]
        assert ra[1:]==rb[1:]
        group=uid.split("_",1)[1] if ds.startswith("l2_") else ra[3]
        clusters.setdefault(group,np.zeros(2,dtype=np.int64))[:]+=[ra[0]-rb[0],ra[1]]
    arr=np.stack([clusters[c] for c in sorted(clusters)])
    totals=arr.sum(axis=0)
    rng=np.random.default_rng(18781)
    samples=arr[rng.integers(0,len(arr),size=(5000,len(arr)))].sum(axis=1)
    return {"difference_pp":100*totals[0]/totals[1],"word_error_difference":int(totals[0]),
            "cluster":("prompt" if ds.startswith("l2_") else "speaker"),"n_clusters":len(arr),
            "percentile_ci95_pp":np.quantile(100*samples[:,0]/samples[:,1],[.025,.975]).tolist()}


def main():
    paths=json.loads((OUT/"evaluation_paths.json").read_text())
    flat=[]; results={}; baseline={}; raw={}; contrasts={}
    for split,sets in SPLITS.items():
        baseline[split]={ds:read_predictions(paths["base_"+split],ds) for ds in sets}
        eval_split="val" if split=="dev" else "test"
        groups=[{json.loads(l)["id"] for l in (ROOT/f"data/followup_18781/stage{i}_{eval_split}.jsonl").read_text().splitlines()} for i in range(1,4)]
        assert set.union(*groups)==set(baseline[split][sets[0]]) and sum(map(len,groups))==len(baseline[split][sets[0]])
        for name in ["lora","fta","cssvd","replay"]:
            trajectory=[]
            for stage in range(4):
                rows=baseline[split] if stage==0 else {ds:read_predictions(paths[f"{name}_stage{stage}"],ds) for ds in sets}
                t=rows[sets[0]]
                for ds in sets:
                    assert rows[ds].keys()==baseline[split][ds].keys()
                    assert all(v[1:]==baseline[split][ds][k][1:] for k,v in rows[ds].items())
                gwers=[wer({uid:t[uid] for uid in g}) for g in groups]
                row={"method":name,"split":split,"stage":stage,"l2_wer":wer(t),
                     **{f"group{i}_wer":v for i,v in enumerate(gwers,1)},
                     "source_clean_wer":wer(rows[sets[1]]),"source_other_wer":wer(rows[sets[2]]),
                     "source_clean_delta_pp":wer(rows[sets[1]])-wer(baseline[split][sets[1]]),
                     "source_other_delta_pp":wer(rows[sets[2]])-wer(baseline[split][sets[2]])}
                row["mean_previous_group_forgetting_pp"]=None if stage<=1 else float(np.mean([
                     gwers[i-1]-trajectory[i][f"group{i}_wer"] for i in range(1,stage)]))
                trajectory.append(row);flat.append(row)
                if stage==3:raw[name,split]=rows
            results[name,split]=trajectory
        for a,b in [("fta","lora"),("cssvd","lora"),("cssvd","fta"),("replay","lora"),("replay","fta"),("replay","cssvd")]:
            contrasts[f"{split}_{a}_minus_{b}"]={d:paired(raw[a,split][d],raw[b,split][d],d) for d in sets}
    pooled={}; pooled_comparisons={}
    for split,sets in SPLITS.items():
        members={}
        for name in ["base","pooled_native_lora","pooled_fta","cssvd_pooled"]:
            path=paths["cssvd_pooled"] if name=="cssvd_pooled" else paths[name+"_"+split]
            rows={ds:read_predictions(path,ds) for ds in sets}
            members[name]=rows
            pooled[f"{split}_{name}"]={"wer":{ds:wer(v) for ds,v in rows.items()},
             "paired_against_base":{d:paired(rows[d],baseline[split][d],d) for d in sets}}
        for a,b in [("cssvd_pooled","pooled_native_lora"),("cssvd_pooled","pooled_fta"),("pooled_fta","pooled_native_lora")]:
            pooled_comparisons[f"{split}_{a}_minus_{b}"]={d:paired(members[a][d],members[b][d],d) for d in sets}
    import hashlib
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    buffers={"source_manifest_sha256":digest(ROOT/"data/manifest_librispeech_replay_1000.jsonl")}
    eligible=json.loads((OUT/"replay_provenance.json").read_text())
    assert buffers["source_manifest_sha256"]==eligible["source_sha256"]
    for stage in (1,2,3):
        path=OUT/f"replay/stage{stage}/replay_buffer.jsonl"
        ids=[json.loads(x)["id"] for x in path.read_text().splitlines()]
        assert ids==eligible["stages"][str(stage)]
        buffers[f"stage{stage}"]={"complete_manifest_sha256":digest(path),"recordings":len(ids)}
    with (OUT/"sequential_wer.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    training={}
    for p in sorted(OUT.glob("*/*/train_summary.json")):
        training[p.parent.relative_to(OUT).as_posix()]=json.loads(p.read_text())
    assert len(training)==13
    summary={"status":"complete","accent_groups":GROUPS,"rows":flat,"paired_final_stage_differences":contrasts,
             "pooled_single_task":pooled,"pooled_method_contrasts":pooled_comparisons,"training":training,"replay_provenance":buffers,
             "forgetting_definition":"Mean current WER minus WER immediately after learning, over earlier accent groups only. Positive means forgetting."}
    t=OUT/"sequential_results.tmp";t.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");t.replace(OUT/"sequential_results.json")
    print("Saved",OUT/"sequential_results.json",flush=True)

if __name__=="__main__":
    main()
