"""Run the frozen native stage with verified memory-placement substitutions."""
from pathlib import Path
import json,os,runpy,sys
R=Path(__file__).resolve().parent
ROOT=R/"project";sys.path.insert(0,str(ROOT))
from scripts import fit_sequential_sft_prompt as fit
from native_memory_preserving import install
train=fit.train_stage
def limited(method,stage,attempt):
    proof=R/f"native_lowmem_{method}_verified.json"
    assert json.loads(proof.read_text())["status"]=="pass"
    install(fit,method,stage,attempt)
    fit.write_json(attempt/"low_memory_protocol.json",{"code_sha256":{p.name:fit.sha256(p) for p in [Path(__file__),R/"native_memory_preserving.py",ROOT/"scripts/sequential_validation_offload.py",*([ROOT/"scripts/sequential_gradient_staging.py",ROOT/"scripts/sequential_offloaded_adamw.py"] if method=="sft" else [])]},"verification_sha256":fit.sha256(proof),"effective_batch":16,"native_microbatch":4 if method=="prompt" else 1,"validation_dtype":"float32","validation_batch":16,"max_new_tokens":424})
    return train(method,stage,attempt)
fit.train_stage=limited
runpy.run_path(str(R/"fit_native_frozen_stage.py"),run_name="__main__")

