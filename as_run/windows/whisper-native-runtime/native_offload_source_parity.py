"""Preserve original physical batches and long singletons for source cache-transport equivalence."""
from pathlib import Path
import json, sys, time
from filelock import FileLock
import psutil
import native_offloaded_reporting_probe as probe
import native_bounded_reporting as base

p=probe.PROJECT; study=base.STUDY; outroot=probe.QUAL
for name in ("base","prompt","sft"):
    ready=outroot/("verified-source-long-"+name+".json")
    if ready.is_file():continue
    with FileLock(str(probe.HERE/"gpu.lock")):
        free=base.free_mib()
        if free>=3116:raise SystemExit(75)
        if free<probe.MIN_FREE or psutil.virtual_memory().available<6000*2**20:raise SystemExit(75)
        cap=min(probe.MAX_CAP,free-base.MARGIN)
        native=study/("common_base_test" if name=="base" else "primary_target_readout/pooled_"+name)
        reference=study/"common_base_test" if name=="base" else p/"runs/data_efficiency_18781"/("test_"+name+"_100")
        native_proto=base.read(native/"run_config.json")["protocol"]
        ref_proto=base.read(reference/"run_config.json")["protocol"]
        for k in ("model_sha256","num_beams","max_new_tokens","normalizer","dtype","batch_size","decode_policy"):
            assert ref_proto[k]==native_proto[k],k
        out=outroot/"source-long"/(name+"-"+str(time.time_ns()))
        out.mkdir(parents=True)
        info={};gold={};manifest_paths={}
        for cohort in ("libri_test_clean","libri_test_other"):
            source=base.records(reference/(cohort+".predictions.jsonl"))
            frozen=ref_proto["manifests"][cohort]
            manifest=p/"data"/frozen["file"];assert base.sha(manifest)==frozen["sha256"]
            truth=base.records(manifest)
            longs=[i for i,v in enumerate(source) if v["duration_seconds"]>30][:2]
            assert min(longs)>32 and len(longs)==2
            ids=[*range(32),*longs]
            for i in ids:assert source[i]["id"]==truth[i]["id"]
            subset=out/(cohort+".qualification-manifest.jsonl")
            subset.write_text("".join(json.dumps(truth[i])+"\n" for i in ids),encoding="utf8")
            manifest_paths[cohort]=str(subset)
            gold[cohort]=[source[i] for i in ids]
            info[cohort]={"native_or_archived_match_reference":str(reference),"reference_predictions_sha256":base.sha(reference/(cohort+".predictions.jsonl")),"original_manifest_sha256":frozen["sha256"],"long_ids":[truth[i]["id"] for i in longs],"long_durations":[source[i]["duration_seconds"] for i in longs],"first_full_batch_rows":32}
        base.save(out/"qualification_manifests.json",manifest_paths)
        args=["--model",str(p/"models/whisper-small"),"--offline","--device","cuda","--dtype","float16","--batch-size","32","--max-new-tokens","424","--num-beams","1","--datasets",*gold,"--max-samples","34","--output-dir",str(out)]
        for k,flag in (("soft_prompt_path","--soft-prompt"),("full_checkpoint_path","--full-checkpoint")):
            if k in native_proto:
                hk=k.replace("_path","_sha256")
                assert native_proto[hk]==ref_proto[hk],hk
                args+=[flag,native_proto[k]]
        base.HISTORY=outroot
        code,attempt=base.attempt(args,cap,free,"offload-source-long-"+name,qualification=True,worker_file=probe.__file__)
        if code:raise SystemExit(code)
        for cohort,expected in gold.items():
            rows=base.records(out/(cohort+".predictions.jsonl"))
            assert len(rows)==len(expected)==34
            for a,b in zip(expected,rows):
                for k in probe.KEYS:
                    if a[k]!=b[k]:raise ValueError(f'{name}/{cohort}/{a["id"]}: {k} differs')
            info[cohort]["word_errors"]=sum(r[k] for r in rows for k in ("substitutions","deletions","insertions"))
            info[cohort]["ref_words"]=sum(len(r["reference_normalized"].split()) for r in rows)
            info[cohort]["peak_allocated_mib"]=base.read(out/(cohort+".metrics.json"))["cuda_peak_allocated_bytes_this_session"]/2**20
        base.save(ready,dict(attempt,rows=68,model=name,qualified_source_subsets=info,transport=base.read(out/"offload_traffic.json")))
        print("Verified two original source physical-32 batches and four long singletons for",name,flush=True)
    time.sleep(1)
