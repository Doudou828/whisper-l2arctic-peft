"""Build a host-independent audit of committed stage implementations and validation selections."""
from pathlib import Path
import hashlib,json,time
R=Path(__file__).resolve().parent
ROOT=R/"project"
OUT=ROOT/"runs/sequential_sft_prompt_18781"
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,x):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2)+"\n",encoding="utf-8");tmp.replace(p)
def main():
    while not (OUT/"fit_verification.json").is_file():time.sleep(20)
    verified=read(OUT/"fit_verification.json")
    assert verified["status"]=="verified"
    records=[]
    for m in ("prompt","sft"):
        for s in (1,2,3):
            p=OUT/m/f"stage{s}/deployment.json";d=read(p);a=ROOT/d["attempt"];ex=read(a/"execution_protocol.json")
            cfg=read(a/"config.json")
            fallback=a/"low_memory_protocol.json"
            mode="FP32 CUDA, pinned inactive state" if fallback.exists() else "ordinary FP32 CUDA"
            platform=d.get("execution_platform","native Windows")
            r={"method":m,"stage":s,"execution":mode,"platform":platform,"seed":cfg["seed"],"stage_seed":cfg["training_seed"],"torch":ex["pytorch"],"transformers":ex["transformers"],"training_microbatch":d["microbatch_size"],"effective_batch":d["effective_batch_size"],"updates":d["steps"],"target_presentations":d["target_presentations"],"validation":{"dtype":"float32","batch":16,"max_new_tokens":424,"best_epoch":d["best_epoch"],"best_step":d["best_step"],"wer_by_epoch_0_to_3":[v["wer_percent"] for v in d["validation"]]},"fit_seconds":d["fit_seconds"],"validation_seconds":d["validation_seconds"],"peak_train_allocated_mib":d["peak_train_allocated_bytes"]/2**20,"peak_train_reserved_mib":d["peak_train_reserved_bytes"]/2**20,"incoming_weights_sha256":d["incoming_weights_sha256"],"selected_weights_sha256":d["deployed_weights_sha256"],"order_sha256":d["order_hashes"],"fit_code_sha256":ex["native_trainer_sha256"],"entrypoint_sha256":ex["entrypoint_sha256"],"windows_file_sync_sha256":ex.get("windows_file_sync_sha256")}
            if fallback.exists():
                details=read(fallback);proof=R/f"native_lowmem_{m}_verified.json"
                assert sha(proof)==details["verification_sha256"]
                r["offload_code_sha256"]=details["code_sha256"]
                r["verified_gpu_memory_placement"]=read(proof)
                log=read(a/"low_memory_execution.json")
                r["allocator_cap_mib"]=log["allocator_cap_mib"]
            records.append(r)
    result={"protocol_sha256":sha(OUT/"protocol.json"),"receipt_verification_sha256":sha(OUT/"fit_verification.json"),"stage_fits":records}
    write(OUT/"fit_execution_modes.json",result)
    print("Verified execution modes for six stages")
if __name__=="__main__":main()

