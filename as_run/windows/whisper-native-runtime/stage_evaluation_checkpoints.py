"""Transfer the original selected tensors and validate the recorded fingerprints."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, tarfile, time, sys
keys=set(sys.argv[1:])
RUNTIME=Path(__file__).resolve().parent
PROJECT=RUNTIME/"project"
REMOTE="/home/dfli/18781/whisper_joint_pilot"
RANK="runs/sequential-method-ranking-18781"
PROPOSAL="runs/proposal-sequence-18781/lora"
POOLED=PROJECT/"runs/data_efficiency_18781"
def digest(path):
 with path.open("rb") as fh:return hashlib.file_digest(fh,"sha256").hexdigest()
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def transfer(files, expected):
 pending=[name for name in files if not (PROJECT/name).exists() or (name in expected and digest(PROJECT/name)!=expected[name])]
 if not pending:return
 print("Copying",pending,flush=True)
 p=subprocess.Popen(["wsl.exe","-d","Ubuntu-Recovered","--cd",REMOTE,"--exec","tar","-chf","-","--",*pending],stdout=subprocess.PIPE)
 try:
  seen=set()
  with tarfile.open(fileobj=p.stdout,mode="r|",bufsize=1024*1024) as source:
   for member in source:
    if member.name not in pending or member.name in seen or not member.isfile():raise ValueError(member.name)
    seen.add(member.name);dest=PROJECT/member.name;dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_name(dest.name+".eval-copy")
    with source.extractfile(member) as stream, temp.open("wb") as sink:shutil.copyfileobj(stream,sink,1024*1024)
    if member.name in expected and digest(temp)!=expected[member.name]:raise ValueError("Fingerprint mismatch "+member.name)
    os.replace(temp,dest);print("Ready",member.name,member.size,flush=True)
  if p.wait()!=0 or seen!=set(pending):raise RuntimeError("Incomplete stage copy")
 finally:
  if p.poll() is None:p.terminate()
transfer([RANK+"/frozen_protocol.json"],{})
for label,pathkey,hashkey in [("prompt","soft_prompt_path","soft_prompt_sha256"),("lora","adapter_path","adapter_sha256"),("bottleneck","adapter_path","adapter_sha256"),("sft","full_checkpoint_path","full_checkpoint_sha256")]:
 if keys and label not in keys:continue
 proto=read(POOLED/f"dev_{label}_100"/"summary.json")["protocol"];folder=proto[pathkey].removeprefix(REMOTE+"/")
 hashes={folder+"/"+name:val for name,val in proto[hashkey].items()};transfer(list(hashes),hashes)
for stage in (3,1,2):
 if keys and f"stage{stage}" not in keys:continue
 folder=f"{PROPOSAL}/stage{stage}"
 weight=folder+"/merged/model.safetensors"; sha=read(PROJECT/folder/"train_summary.json")["merged_sha256"]
 transfer([folder+"/merged/"+name for name in ("config.json","generation_config.json","full_tuning_config.json")]+[weight],{weight:sha})
print("All seven external checkpoints authenticated",flush=True)
