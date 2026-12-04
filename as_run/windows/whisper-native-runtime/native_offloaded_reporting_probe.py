"""Isolated equivalence and capacity check for exact FP16 cross-attention cache relocation."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import native_bounded_reporting as base

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"
QUAL = HERE / "reporting_offload_qualification_v2"
DATASETS = ("l2_val_dual", "libri_dev_clean", "libri_dev_other")
KEYS = ("id", "reference", "hypothesis", "reference_normalized", "hypothesis_normalized",
        "generation_limit_reached", "hits", "substitutions", "deletions", "insertions")
MIN_FREE = 1850
MAX_CAP = 1950

def worker(cap, receipt, args):
    import torch
    from seqbn_generation_cache import offload_validation_cross_cache
    torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0,str(PROJECT))
    try:
        spec = importlib.util.spec_from_file_location("frozen_report_eval",base.EVAL)
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        original = evaluator.transcribe_batch
        traffic = {"batches":0,"prefills":0,"restored_bytes":0,"inference_seconds":0.0,
                   "attempt_id":receipt.parent.name,"peak_live_bytes":0}
        folder = base.fixed_args(args,qualification="--max-samples" in args)
        subset=folder/"qualification_manifests.json"
        if "--max-samples" in args and subset.is_file():
            if not folder.resolve().is_relative_to(QUAL.resolve()):raise ValueError("Invalid qualification folder")
            for name,manifest in base.read(subset).items():
                evaluator.DATASETS[name]=(evaluator.DATASETS[name][0],manifest)
        if "--max-samples" in args and (folder/"ordinary-reference-only").is_file():
            if not folder.resolve().is_relative_to(QUAL.resolve()):raise ValueError("Invalid ordinary reference folder")
            sys.argv=[str(base.EVAL),*args]
            evaluator.main()
            return
        def park_decoder(model):
            from contextlib import contextmanager
            @contextmanager
            def scope():
                decoder=model.model.decoder
                params=tuple(dict.fromkeys([*decoder.parameters(),*model.proj_out.parameters()]))
                def move(device):
                    with torch.inference_mode(False),torch.no_grad():
                        for param in params:
                            if param.device.type!=device:param.data=param.detach().to(device)
                        for module in decoder.modules():
                            for key,value in module._buffers.items():
                                if value is not None and value.device.type!=device:
                                    module._buffers[key]=value.to(device)
                def before_encoder(mod,inputs):
                    move("cpu")
                    torch.cuda.empty_cache()
                def after_encoder(mod,inputs,output):
                    torch.cuda.empty_cache()
                    move("cuda")
                left=model.model.encoder.register_forward_pre_hook(before_encoder)
                right=model.model.encoder.register_forward_hook(after_encoder)
                try:yield
                finally:
                    left.remove()
                    right.remove()
            return scope()
        def transcribe(model, *a, **kw):
            if (receipt.parent/"yield-to-ordinary").exists():
                raise RuntimeError("Reporting capacity recovered; resume from the preceding complete physical batch")
            t=time.perf_counter()
            # Release unused tensor storage from preceding short/long shapes before admission.
            torch.cuda.empty_cache()
            with park_decoder(model),offload_validation_cross_cache(model,minimum_batch=1) as activity:
                answer = original(model,*a,**kw)
            if not activity["prefills"]:
                raise RuntimeError("The cache offload did not engage")
            traffic["batches"]+=1
            for k in ("prefills","restored_bytes"):traffic[k]+=activity[k]
            traffic["inference_seconds"]+=time.perf_counter()-t
            traffic["peak_live_bytes"]=max(traffic["peak_live_bytes"],torch.cuda.max_memory_allocated())
            base.save(receipt.parent/"cache-activity.json",traffic)
            base.save(folder/"offload_traffic.json",traffic)
            return answer
        evaluator.transcribe_batch=transcribe
        sys.argv=[str(base.EVAL),*args]
        evaluator.main()
    except BaseException as error:
        base.save(receipt,{"type":type(error).__name__,"message":str(error)})
        raise

def proof_reference(label):
    area=base.STUDY
    mapping={
      "base":(area/"common_base_dev",DATASETS),
      "lora":(area/"common_pooled_lora_dev",DATASETS),
      "adapter":(area/"common_pooled_adapter_test",("l2_test_dual","libri_test_clean","libri_test_other")),
      "prompt":(area/"primary_target_readout/pooled_prompt",("l2_test_dual",)),
      "sft":(area/"primary_target_readout/pooled_sft",("l2_test_dual",)),
    }
    return mapping[label]

def proof(label,rows,cap,free):
    folder,cohorts=proof_reference(label)
    proto=base.read(folder/"run_config.json")["protocol"]
    manifest=base.read(base.STUDY/"frozen_protocol.json")
    assert manifest["evaluator_sha256"]==base.sha(base.EVAL)
    spec=next(((k,flag) for k,flag in (("soft_prompt_path","--soft-prompt"),("full_checkpoint_path","--full-checkpoint"),("adapter_path","--adapter")) if k in proto),None)
    stamp=str(time.time_ns());out=QUAL/"prefixes"/(label+"-"+stamp)
    args=["--model",str(PROJECT/"models/whisper-small"),"--offline","--device","cuda","--dtype","float16","--batch-size","32","--max-new-tokens","424","--num-beams","1","--datasets",*cohorts,"--max-samples",str(rows),"--output-dir",str(out)]
    if spec:args.extend([spec[1],proto[spec[0]]])
    base.HISTORY=QUAL
    code,attempt=base.attempt(args,cap,free,"offload-"+label,qualification=True,worker_file=__file__)
    if code:return code
    assert base.read(out/"summary.json")["environment"]==base.read(folder/"summary.json")["environment"]
    observed={}
    for name in cohorts:
        history=folder/(name+".predictions.jsonl");gold=base.records(history)
        actual=base.records(out/(name+".predictions.jsonl"))
        assert len(actual)==rows and base.complete_boundary([v["duration_seconds"]>30 for v in gold],rows)==rows
        for a,b in zip(gold,actual):
            for k in KEYS:
                if a[k]!=b[k]:raise ValueError(f"{label}/{name}/{a['id']}: mismatch in {k}")
        metrics=base.read(out/(name+".metrics.json"))
        observed[name]={"rows":rows,"ref_words":metrics["reference_words"],"word_errors":sum(metrics[k] for k in ("substitutions","deletions","insertions")),"peak_allocated_mib":metrics["cuda_peak_allocated_bytes_this_session"]/2**20,"full_reference_predictions_sha256":base.sha(history)}
    receipt=dict(attempt,model=label,qualification_only=True,recordings=sum(o["rows"] for o in observed.values()),
                 cohorts=observed,reference=str(folder),evaluator_sha256=base.sha(base.EVAL),cache_helper_sha256=base.sha(HERE/"seqbn_generation_cache.py"),traffic=base.read(out/"offload_traffic.json"))
    base.save(QUAL/("verified-"+label+".json"),receipt)
    print("OFFLOAD VERIFIED",label,json.dumps(observed),flush=True)
    return 0

def run_scientific_locked(args,free,log,authorization):
    import psutil
    expected=[QUAL/("verified-"+name+".json") for name in ("base","lora","adapter","prompt","sft")]
    expected += [QUAL/("verified-source-long-"+name+".json") for name in ("base","prompt","sft")]
    if not all(path.is_file() and base.sha(path)==authorization.get("receipts",{}).get(path.name) for path in expected):
        raise RuntimeError("Cache-relocation validation receipts changed")
    fingerprints={base.EVAL:"frozen_evaluator_sha256",HERE/"seqbn_generation_cache.py":"transport_sha256",
                  Path(__file__):"worker_sha256",HERE/"native_bounded_reporting.py":"supervisor_sha256"}
    if any(base.sha(path)!=authorization[key] for path,key in fingerprints.items()):
        raise RuntimeError("Qualified numerical evaluator, cache transport, worker or supervisor changed")
    if free<MIN_FREE or psutil.virtual_memory().available<6000*2**20:return base.BUSY
    cap=min(MAX_CAP,free-base.MARGIN)
    if cap<math.ceil(authorization["maximum_observed_peak_mib"])+96:return base.BUSY
    out=base.fixed_args(args).resolve()
    import hashlib
    retry_file=base.HISTORY/"retry"/("cross-kv-"+hashlib.sha256(str(out).encode()).hexdigest()+".json")
    if retry_file.is_file():
        previous=base.read(retry_file)
        if time.time()-previous["time"]<120 and free<previous["free"]+64:return base.BUSY
    status,attempt=base.attempt(args,cap,free,"cross-kv-decode",public_log=log,worker_file=__file__,mode_name="cross-kv-offload")
    if status==base.BUSY:base.save(retry_file,{"time":time.time(),"free":free,"output":str(out),"error":attempt["error"]})
    return status

def main():
    if len(sys.argv)>1 and sys.argv[1]=="_worker":
        worker(int(sys.argv[2]),Path(sys.argv[3]),sys.argv[4:])
        return 0
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,default=32)
    parser.add_argument("--labels",nargs="+",default=["base","prompt","sft","adapter","lora"])
    args=parser.parse_args()
    import psutil
    from filelock import FileLock
    for label in args.labels:
        receipt=QUAL/("verified-"+label+".json")
        if receipt.exists():continue
        while True:
            with FileLock(str(HERE/"gpu.lock")):
                free=base.free_mib();host=psutil.virtual_memory().available/2**20
                if free>=3116:
                    print("Ordinary/qualified-cap reporter has priority at",free,"MiB; exiting isolated probe",flush=True)
                    return base.BUSY
                if free<MIN_FREE or host<6000:
                    print("Insufficient probe headroom",free,host,flush=True);return base.BUSY
                cap=min(MAX_CAP,free-base.MARGIN)
                code=proof(label,args.rows,cap,free)
            if code:
                print("Isolated offload blocked",label,"initial free",free,"cap",cap,flush=True);return code
            break
        time.sleep(2)
    return 0
if __name__=="__main__":raise SystemExit(main())
