from pathlib import Path
import tarfile,json,hashlib,subprocess,time,os
runtime=Path(__file__).resolve().parent
project=runtime/"project"
wsl="/home/dfli/18781/whisper_joint_pilot"
out="runs/sequential_sft_prompt_18781"
names=[out+"/"+n for n in ["protocol.json","stage0.json","expected_order_sha256.json",*[f"stage{s}_order_indices.json" for s in range(1,4)]]]
names+=["runs/data_efficiency_18781/fit_sft_100/config.json"]
names+=["scripts/"+n for n in ["fit_sequential_sft_prompt.py","run_sequential_sft_prompt.py","freeze_sequential_sft_prompt_order.py","verify_sequential_sft_prompt.py","train_full.py","train_soft_prompt.py","soft_prompt.py","training_checkpoint.py","eval_whisper.py"]]
names += ["data/followup_18781/stage"+str(s)+"_"+kind+".jsonl" for s in [1,2,3] for kind in ["train","val","test"]]
archive=runtime/"frozen-sequential-inputs.tar"
# Stream exact WSL bytes to a single ordinary Windows file.
with archive.open("wb") as sink:
 res=subprocess.run(["wsl.exe","-d","Ubuntu-Recovered","--cd",wsl,"--exec","tar","-cf","-",*names],stdout=sink,timeout=420)
if res.returncode:
 archive.rename(archive.with_suffix(".incomplete"))
 raise SystemExit(res.returncode)
with tarfile.open(archive,"r:") as tar:
 members=tar.getmembers()
 assert {m.name for m in members}==set(names) and all(m.isfile() for m in members)
 for m in members:
  dest=project/m.name
  dest.parent.mkdir(parents=True,exist_ok=True)
  content=tar.extractfile(m).read()
  if dest.exists() and dest.read_bytes()==content:continue
  tmp=dest.with_name(dest.name+".frozen-copy")
  tmp.write_bytes(content);os.replace(tmp,dest)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
rec=project/out
protocol=json.loads((rec/"protocol.json").read_text())
for k,v in protocol["code_sha256"].items():assert sha(project/"scripts"/k)==v,k
for k,v in protocol["order_sha256"].items():assert sha(rec/k)==v,k
records={}
for stage in (1,2,3):
 for split in ("train","val","test"):
  p=project/"data/followup_18781"/f"stage{stage}_{split}.jsonl"
  assert sha(p)==protocol["manifests_sha256"][p.name]
  records[p.stem]=sum(1 for _ in p.open(encoding="utf-8"))
expected=json.loads((rec/"expected_order_sha256.json").read_text())
for stage in (1,2,3):
 rows=[json.loads(l)["id"] for l in (project/"data/followup_18781"/f"stage{stage}_train.jsonl").open(encoding="utf-8")]
 orders=json.loads((rec/f"stage{stage}_order_indices.json").read_text())
 for order,epoch_hash in zip(orders,expected[f"stage{stage}"],strict=True):
  assert sorted(order)==list(range(len(rows)))
  ids=[rows[i] for i in order]
  for key,parts in [("full",ids),("drop_last_prefix",ids[:len(ids)//16*16])]:
   assert hashlib.sha256(("\n".join(parts)+"\n").encode()).hexdigest()==epoch_hash[key],(stage,key)
result={"status":"verified","files":len(names),"stage_record_counts":records,"independent_full_and_LoRA_prefix_order_hashes":18,"protocol_sha256":sha(rec/"protocol.json"),"base_config_sha256":sha(project/"runs/data_efficiency_18781/fit_sft_100/config.json")}
(runtime/"frozen-sequential-inputs-verification.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result),flush=True)
