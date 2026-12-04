"""Copy the selected native weights, validation evidence and receipts to WSL without overwriting earlier attempts."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

SOURCE=Path(__file__).resolve().parent/"project"
DEST=Path("/home/dfli/18781/whisper_joint_pilot")
RUN=Path("runs/sequential_sft_prompt_18781")
AUDIT=DEST/RUN/"native_mirror"
AUDIT.mkdir(exist_ok=True)
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def copy_new(source,dest):
    before=sha(source)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha(dest)!=before:raise RuntimeError(f"Existing independent file differs: {dest}")
        return before
    tmp=dest.with_name("."+dest.name+".native-mirror-"+str(os.getpid()))
    with source.open("rb") as src,tmp.open("xb") as out:
        shutil.copyfileobj(src,out,length=2**21);out.flush();os.fsync(out.fileno())
    if sha(tmp)!=before:raise IOError(f"Copy checksum mismatch {source}")
    try:os.link(tmp,dest)
    except FileExistsError:
        if sha(dest)!=before:raise
    tmp.unlink()
    return before
def save_new(path,item):
    tmp=path.with_name("."+path.name+"-"+str(os.getpid()))
    txt=(json.dumps(item,indent=2,sort_keys=True)+"\n").encode();tmp.write_bytes(txt)
    try:os.link(tmp,path)
    except FileExistsError:
        if path.read_bytes()!=txt:raise
    tmp.unlink()
def mirror(method,stage):
    rel=RUN/method/f"stage{stage}/deployment.json"
    src=SOURCE/rel
    data=json.loads(src.read_text(encoding="utf-8"))
    attempt=Path(data["attempt"])
    assert attempt.is_relative_to(rel.parent/"attempts")
    listing={}
    desired=set()
    for actual in (SOURCE/attempt).rglob("*"):
        if not actual.is_file():continue
        sub=actual.relative_to(SOURCE/attempt)
        if sub.parts[0]=="checkpoints":continue
        desired.add(attempt/sub)
    if data["checkpoint"]:
        ckpt=Path(data["checkpoint"])
        assert ckpt.is_relative_to(RUN)
        for sub in (SOURCE/ckpt).rglob("*"):
            if sub.is_file():desired.add(sub.relative_to(SOURCE))
    for file in sorted(desired):
        listing[file.as_posix()]=copy_new(SOURCE/file,DEST/file)
    if data["checkpoint"]:
        weight=Path(data["checkpoint"])/("model.safetensors" if data["kind"]=="full" else "soft_prompt.safetensors")
        assert listing[weight.as_posix()]==data["deployed_weights_sha256"]
    for val in data["validation"]:
        pred=Path(val["predictions"])
        assert pred.as_posix() in listing
        with (DEST/pred).open(encoding="utf-8") as f:assert sum(1 for _ in f)==val["utterances"]
    if stage>1:
        prev=DEST/RUN/method/f"stage{stage-1}/deployment.json"
        prv=json.loads(prev.read_text())
        assert prv["deployed_weights_sha256"]==data["incoming_weights_sha256"]
    # The scoring receipt appears only after all required normalized paths exist.
    listing[rel.as_posix()]=copy_new(src,DEST/rel)
    save_new(AUDIT/f"{method}-stage{stage}.json",{"method":method,"stage":stage,"selected_sha256":data["deployed_weights_sha256"],"file_sha256":listing})
    print("Verified native mirror",method,stage,len(listing),"files",flush=True)

def main():
    bad=RUN/"prompt/stage1/attempts/001"
    if (SOURCE/bad).is_dir():
        prior=bad.parent/"native_windows_001_incomplete"
        for f in (SOURCE/bad).rglob("*"):
            if f.is_file():copy_new(f,DEST/prior/f.relative_to(SOURCE/bad))
        print("Retained the distinct incomplete native prompt attempt",flush=True)
    while True:
        complete=0
        for method in ("prompt","sft"):
            for stage in range(1,4):
                audit=AUDIT/f"{method}-stage{stage}.json"
                if audit.exists():complete+=1;continue
                if not (SOURCE/RUN/method/f"stage{stage}/deployment.json").exists():break
                mirror(method,stage);complete+=1
        if complete==6:break
        time.sleep(20)
    subprocess.run([sys.executable,str(DEST/"scripts/verify_sequential_sft_prompt.py")],cwd=DEST,check=True)
    print("Verified all six mirrored stages",flush=True)
if __name__=="__main__":main()
