from pathlib import Path
import os, sys, shutil, json, time
from concurrent.futures import ThreadPoolExecutor
runtime=Path.cwd()/"whisper-native-runtime"
root=runtime/"project"
root.mkdir(exist_ok=True)
src=Path(r"\\wsl.localhost\Ubuntu-Recovered\home\dfli\18781\whisper_joint_pilot")
def stage(rel):
 rel=Path(rel)
 if rel.is_absolute() or ".." in rel.parts:raise ValueError(f"Expected a project relative path: {rel}")
 s=src/rel; d=root/rel
 d.parent.mkdir(parents=True,exist_ok=True)
 if not d.exists() or d.stat().st_size!=s.stat().st_size:
  tmp=d.with_name(d.name+".copying");shutil.copyfile(s,tmp);tmp.replace(d)
 return d
static=list((src/"scripts").glob("*.py"))+list((src/"models/whisper-small").glob("*"))+list((src/"data").glob("manifest*.jsonl"))+list((src/"data/followup_18781").glob("*"))
static+=[src/"runs/data_efficiency_18781/fit_sft_100/config.json"]
for f in ("protocol.json","stage0.json","expected_order_sha256.json","stage1_order_indices.json","stage2_order_indices.json","stage3_order_indices.json"):
 static.append(src/"runs/sequential_sft_prompt_18781"/f)
static=[x.relative_to(src) for x in static if x.is_file()]
for rel in static:stage(rel)
print("Source, config, frozen order, model and manifests staged",flush=True)
for group,sets in [("target",("train_dual","val_dual","test_dual")),("source",("librispeech_dev_clean","librispeech_dev_other","librispeech_test_clean","librispeech_test_other"))]:
 paths=[]
 for name in sets:
  for line in (root/"data"/f"manifest_{name}.jsonl").open(encoding="utf-8"):
   row=json.loads(line);paths.append(row["audio"])
 unique=list(dict.fromkeys(paths))
 print(group,len(unique),"files",flush=True)
 with ThreadPoolExecutor(6) as pool:
  for i, dest in enumerate(pool.map(stage,unique),1):
   if i%2000==0:print(group,i,flush=True)
 print(group,"complete",flush=True)
