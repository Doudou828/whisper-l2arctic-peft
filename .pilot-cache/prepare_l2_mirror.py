"""Restore the pinned L2-ARCTIC mirror. Run from the project root."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,re,struct,subprocess,sys,zipfile,zlib
from pathlib import Path
from urllib.request import urlopen
root=Path.cwd()
sys.path.insert(0,str(root))
from split_l2arctic import SPEAKERS_META
cache=root/".pilot-cache"/"l2-v5"
cache.mkdir(exist_ok=True)
stage=cache/"verified-corpus"
stage.mkdir(exist_ok=True)
revision="cc02fd37197966e5de11ad737f7affd577c61992"
repo="chikingsley/l2-arctic-release-v5.0"
tree=json.load(urlopen("https://huggingface.co/api/datasets/"+repo+"/tree/"+revision+"?limit=100",timeout=30))
entries={r["path"]:r for r in tree}
def acquire(name):
 info=entries[name]; dest=cache/name;tmp=dest.with_suffix(".partial")
 if not dest.exists():
  url=f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
  subprocess.run(["curl","-fsSL","--retry","4","--retry-all-errors","--connect-timeout","15","--speed-time","60","--speed-limit","1000","-C","-","-o",str(tmp),url],check=True)
  if tmp.stat().st_size!=info["size"]:raise ValueError(name+" size differs")
  tmp.replace(dest)
 with dest.open("rb") as f:
  if "lfs" in info:
   digest=hashlib.sha256()
   for block in iter(lambda:f.read(1024*1024),b""):
    digest.update(block)
   actual=digest.hexdigest();expected=info["lfs"]["oid"]
  else:
   actual=hashlib.sha1(f"blob {info['size']}\0".encode()+f.read()).hexdigest();expected=info["oid"]
  if actual!=expected:raise ValueError("Checksum mismatch "+name)
 if name.endswith(".zip"):
  sp=name[:-4];stats={"wav":0,"transcript":0}
  if sp=="ABA" and Path(".pilot-cache/l2-zip-parts/0000").exists():
   with open(".pilot-cache/l2-zip-parts/0000","rb") as f: header=f.read(30)
   expected_crc,_,expected_size=struct.unpack_from("<III",header,14)
   with dest.open("rb") as f:
    crc=0
    while block:=f.read(2**20):crc=zlib.crc32(block,crc)
   assert expected_size==dest.stat().st_size and expected_crc==crc, "Team archive member mismatch"
  with zipfile.ZipFile(dest) as z:
   for item in z.infolist():
    pieces=item.filename.split("/")
    if len(pieces)<2 or "__MACOSX" in pieces:continue
    folder,fn=pieces[-2:]
    if folder not in stats or not re.fullmatch(r"arctic_[ab]\d+\." + ("wav" if folder=="wav" else "txt"),fn):continue
    out=stage/sp/folder/fn
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(z.read(item))
    stats[folder]+=1
   assert min(stats.values())>0
  print(sp,stats,flush=True)
 else:
  (stage/name).write_bytes(dest.read_bytes());print(name,"verified",flush=True)
 return {"file":name,"bytes":info["size"],"hash":actual,"digest":"sha256" if "lfs" in info else "git-blob-sha1"}
names=["PROMPTS","LICENSE"]+[s+".zip" for s in sorted(SPEAKERS_META)]
with ThreadPoolExecutor(max_workers=5) as pool:
 provenance=[v.result() for v in as_completed([pool.submit(acquire,n) for n in names])]
(cache/"source.json").write_text(json.dumps({"repository":repo,"revision":revision,"members":sorted(provenance,key=lambda x:x["file"])},indent=2))
stage.rename(root/"l2arctic_release_v5.0")
print("All 24 speaker archives and PROMPTS verified",flush=True)
