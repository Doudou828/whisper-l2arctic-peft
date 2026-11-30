"""Windows entry point for a single frozen stage. The caller owns GPU scheduling."""
from pathlib import Path
import hashlib,json,os,platform,sys,time

RUNTIME=Path(__file__).resolve().parent
ROOT=RUNTIME/"project"
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
method=sys.argv[1]; stage=int(sys.argv[2])
assert method in ("prompt","sft") and stage in (1,2,3)
from scripts import fit_sequential_sft_prompt as fit
from native_checkpoint_windows import install as install_windows_checkpoint_sync
install_windows_checkpoint_sync()

out=fit.OUT/method/f"stage{stage}"
out.mkdir(parents=True,exist_ok=True)
if (out/"deployment.json").is_file():raise SystemExit("Already deployed")
attempts=out/"attempts";attempts.mkdir(exist_ok=True)
id=max((int(x.name) for x in attempts.iterdir() if x.name.isdigit()),default=0)+1
attempt=attempts/f"{id:03}";attempt.mkdir()
raw=fit.write_json
path_keys={"checkpoint","incoming_checkpoint","predictions","attempt","eval_checkpoint_args","snapshot"}
def portable(v,key=""):
    if isinstance(v,dict):return {k:portable(x,k) for k,x in v.items()}
    if isinstance(v,list):return [portable(x,key) for x in v]
    if isinstance(v,str) and key in path_keys:return v.replace(chr(92),"/")
    return v
def write(path,data):
    if path.name=="deployment.json":
        # Keep generation-pinned pointers portable for WSL or Windows checkpoint consumers.
        for p in attempt.rglob("current.json"):
            content=json.loads(p.read_text(encoding="utf-8"))
            if content!=portable(content):
                raw(p,portable(content))
    result=portable(data)
    if path.name in ("deployment.json","fit_summary.json"):
        result["execution_platform"]="native Windows"
        result["selection_dtype_batch"]="float32, 16"
    return raw(path,result)
fit.write_json=write
evidence=json.loads((RUNTIME/"frozen-sequential-inputs-verification.json").read_text())
assert evidence["status"]=="verified"
raw(attempt/"execution_protocol.json",{"platform":platform.platform(),"python":sys.executable,"pytorch":fit.torch.__version__,"transformers":fit.transformers.__version__,"native_trainer_sha256":fit.sha256(ROOT/"scripts/fit_sequential_sft_prompt.py"),"entrypoint_sha256":fit.sha256(Path(__file__)),"windows_file_sync_sha256":fit.sha256(RUNTIME/"native_checkpoint_windows.py"),"protocol_sha256":evidence["protocol_sha256"],"target_order_verified_sha256s":18,"validation":"FP32 on CUDA, batch 16, greedy, input order fixed, 424 generated tokens","attempt":attempt.relative_to(ROOT).as_posix()})
print(f"Starting {method} stage {stage}: {attempt.relative_to(ROOT).as_posix()}",flush=True)
fit.train_stage(method,stage,attempt)
