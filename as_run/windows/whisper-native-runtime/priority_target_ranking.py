"""Read out the primary endpoint once all selections are frozen, before the longer source-set scoring."""
from pathlib import Path
import json,sys,time
from filelock import FileLock
R=Path(__file__).resolve().parent
P=R/"project"
sys.path.insert(0,str(P/"scripts"))
import redecode_sequential_method_ranking as runner
import run_sequential_method_ranking as study
import native_bounded_reporting as reporting
out=study.OUT/"primary_target_readout"
def check(folder,spec):
 cfg=study.read(folder/"run_config.json")["protocol"]
 base=runner.archived(None,"test")["protocol"]
 cohort="l2_test_dual"
 fields=("model_sha256","normalizer","num_beams","max_new_tokens","max_samples","batch_size","device","dtype","decode_policy","seed")
 if any(cfg[k]!=base[k] for k in fields) or cfg["manifests"][cohort]!=base["manifests"][cohort]:
  raise ValueError("Protocol mismatch "+str(folder))
 kind=spec["kind"]
 if kind!="base":
  hashes=cfg[study.FINGERPRINT[kind]]
  checkpoint=P/spec["checkpoint"]
  if (checkpoint/"current.json").is_file():checkpoint=checkpoint/study.read(checkpoint/"current.json")["snapshot"]
  if Path(cfg[runner.PATH_FIELDS[kind]]).resolve()!=checkpoint.resolve():raise ValueError("Unexpected checkpoint")
  for name,h in hashes.items():
   if study.digest(checkpoint/name)!=h:raise ValueError("Changed checkpoint")
  if any(hashes.get(f)!=h for f,h in spec.get("hashes",{}).items()):raise ValueError("Archived checkpoint differs")
 ids={};pred=folder/(cohort+".predictions.jsonl")
 with (P/"data/manifest_test_dual.jsonl").open(encoding="utf8") as stream:truth={v["id"]:v["text"] for v in map(json.loads,stream)}
 with pred.open(encoding="utf8") as fp:
  for row in map(json.loads,fp):
   i=row["id"]
   if i in ids or truth.get(i)!=row["reference"]:raise ValueError("ID/reference mismatch")
   h,s,d,n=(row[k] for k in ("hits","substitutions","deletions","insertions"))
   ids[i]=(s+d+n,h+s+d)
 if ids.keys()!=truth.keys() or len(ids)!=1011:raise ValueError("Cohort mismatch")
 errors=sum(x[0] for x in ids.values()); words=sum(x[1] for x in ids.values())
 if words!=9027:raise ValueError("Reference words differ")
 return {"utterances":1011,"word_errors":errors,"words":words,"wer_percent":100*errors/words,"source":folder.relative_to(P).as_posix()}
def run():
 specs={}
 print("Native capacity-aware target reporter is waiting for all sequential selections.",flush=True)
 while not all(study.deployed(m,s) for m in runner.LABELS for s in (1,2,3)):time.sleep(40)
 for method in runner.LABELS:
  specs["pooled_"+method]=runner.pooled_spec(method)
  specs[method+"_stage3"]=runner.ready_spec(method,3)
 if not all(specs.values()):raise ValueError("Checkpoint staging incomplete")
 out.mkdir(parents=True,exist_ok=True)
 results={};keys={}
 for label,spec in specs.items():
  key=(spec["kind"],spec.get("checkpoint"))
  canonical=study.OUT/f"common_{label}_test"
  folder=canonical if (canonical/"l2_test_dual.metrics.json").is_file() else keys.get(key,out/label)
  if not (folder/"l2_test_dual.metrics.json").is_file():
   args=["--model",str(P/"models/whisper-small"),"--offline","--device","cuda","--dtype","float16","--batch-size","32",
         "--max-new-tokens","424","--datasets","l2_test_dual","--output-dir",str(folder)]
   if spec["kind"]!="base":args += [study.FLAGS[spec["kind"]],str(P/spec["checkpoint"])]
   while True:
    with FileLock(str(R/"gpu.lock")):
     code=reporting.run_locked(args,public_log=out/(label+".log"))
    if code==0:break
    if code!=reporting.BUSY:raise RuntimeError(f"Unexpected reporting exit {code}")
    time.sleep(20)
  results[label]=check(folder,spec);keys[key]=folder
  print(label,results[label],flush=True)
 study.save(out/"primary_target_readout.json",results)
if __name__=="__main__":
 with FileLock(str(study.OUT/".primary-target-controller"),timeout=0):run()
