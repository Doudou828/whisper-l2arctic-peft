from pathlib import Path
import hashlib, json, shutil, subprocess, zipfile, time, tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
root=Path.cwd()/"whisper-native-runtime/project"
staging=root.parent/"netcache"
staging.mkdir(parents=True,exist_ok=True)
src=Path("Whisper_Proposal_Results/experiment-code-and-protocols.zip")
def digest(p):
 with p.open("rb") as fp:return hashlib.file_digest(fp,"sha256").hexdigest()
def download(url, dest, expected):
 if dest.is_file() and digest(dest)==expected:return
 temp=dest.with_name(dest.name+".network")
 dest.parent.mkdir(parents=True,exist_ok=True)
 subprocess.run(["curl.exe","-fsSL","--retry","3","--connect-timeout","15","--speed-time","60","--speed-limit","1000","-o",str(temp),url],check=True)
 if digest(temp)!=expected:raise ValueError("Content hash differs: "+dest.name)
 temp.replace(dest)
with zipfile.ZipFile(src) as z:
 spec=json.load(z.open("runs/joint-pilot-18781-clean-other/pilot_config.json"))["model_sha256"]
 corpus=json.load(z.open(".pilot-cache/l2-v5/source.json"))
 for name in z.namelist():
  if (name.startswith("data/") and name.endswith((".json",".jsonl"))) or name=="runs/data_efficiency_18781/fit_sft_100/config.json":
   dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(name))
def model(item):
 name,h=item;dst=root/"models/whisper-small"/name
 download("https://huggingface.co/openai/whisper-small/resolve/973afd24965f72e36ca33b3055d56a652f456b4d/"+name,dst,h)
 return name
def speaker(arg):
 sp,group,index,wanted=arg
 dest=staging/(sp+".zip")
 download(f"https://huggingface.co/datasets/{corpus['repository']}/resolve/{corpus['revision']}/{sp}.zip",dest,index["hash"])
 extracted=set()
 with zipfile.ZipFile(dest) as z:
  for zi in z.infolist():
   parts=zi.filename.split("/")
   if len(parts)<2 or parts[-2]!="wav":continue
   fn=parts[-1]
   if fn not in wanted:continue
   fname=root/"l2arctic_release_v5.0"/sp/"wav"/fn
   fname.parent.mkdir(parents=True,exist_ok=True)
   tmp=fname.with_suffix(".verified");tmp.write_bytes(z.read(zi));tmp.replace(fname);extracted.add(fn)
 if extracted!=wanted:raise ValueError(sp+" has missing target audio")
 dest.unlink()
 print("group",group,sp,len(extracted),flush=True)
orders={}
for i in (1,2,3):
 items=defaultdict(set)
 for part in ("train","val","test"):
  for row in map(json.loads,(root/f"data/followup_18781/stage{i}_{part}.jsonl").read_text().splitlines()):
   items[row["speaker_id"]].add(Path(row["audio"]).name)
 orders[i]=dict(items)
index={r["file"]:r for r in corpus["members"]}
with ThreadPoolExecutor(5) as ex:
 mf=[ex.submit(model,i) for i in spec.items()]
 for i in mf:i.result()
 print("All pinned model files matched the recorded SHA256",flush=True)
 for group, speakers in orders.items():
  futures=[ex.submit(speaker,(sp,group,index[sp+".zip"],wanted)) for sp,wanted in speakers.items()]
  for f in futures:f.result()
  (staging/f"stage{group}-target-ready").write_text("verified")
  print("stage",group,"target data ready",flush=True)

