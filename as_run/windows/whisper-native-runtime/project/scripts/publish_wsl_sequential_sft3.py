"""Copy the WSL-selected stage into the Windows scoring workspace; publish its receipt last."""
import hashlib,json,os,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WIN=Path("/mnt/c/Users/Dongfeng Li/Documents/ChatGPT/18781/whisper-native-runtime/project")
RUN=Path("runs/sequential_sft_prompt_18781")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def copy(src,dst):
    code=sha(src)
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        assert sha(dst)==code,f"Different existing file: {dst}"
        return code
    temp=dst.with_name("."+dst.name+".stage3-"+str(os.getpid()))
    with src.open("rb") as a,temp.open("xb") as b:
        shutil.copyfileobj(a,b,length=2**21);b.flush();os.fsync(b.fileno())
    assert sha(temp)==code
    if dst.exists():
        assert sha(dst)==code;temp.unlink()
    else:temp.rename(dst)
    return code
def read(p):return json.loads(p.read_text())
def main():
    rel=RUN/"sft/stage3";key=rel/"deployment.json";d=read(ROOT/key)
    assert d["method"]=="sft" and d["stage"]==3 and d["steps"]==579 and len(d["validation"])==4
    assert d["execution_platform"]=="WSL Ubuntu-Recovered"
    assert read(WIN/RUN/"sft/stage2/deployment.json")["deployed_weights_sha256"]==d["incoming_weights_sha256"]
    # Keep the abandoned second native attempt independent of the accepted third WSL attempt.
    raw=rel/"attempts/002"
    assert (WIN/raw/"non_deployed_attempt.json").exists()
    for p in (WIN/raw).rglob("*"):
        if p.is_file():copy(p,ROOT/raw/p.relative_to(WIN/raw))
    a=Path(d["attempt"]);selected=Path(d["checkpoint"])
    desired=set()
    for p in (ROOT/a).rglob("*"):
        if p.is_file() and p.relative_to(ROOT/a).parts[0]!="checkpoints":desired.add(p.relative_to(ROOT))
    for p in (ROOT/selected).rglob("*"):
        if p.is_file():desired.add(p.relative_to(ROOT))
    for n in ["started.json","qualification.json","continue.json"]:
        q=RUN/"wsl_stage3_exclusive"/n
        if (ROOT/q).exists():desired.add(q)
    hashes={}
    for p in sorted(desired):hashes[p.as_posix()]=copy(ROOT/p,WIN/p)
    assert sha(WIN/selected/"model.safetensors")==d["deployed_weights_sha256"]
    for v in d["validation"]:
        p=WIN/v["predictions"]
        with p.open(encoding="utf-8") as f:assert sum(1 for _ in f)==v["utterances"]
    hashes[key.as_posix()]=copy(ROOT/key,WIN/key)
    output=ROOT/RUN/"wsl_stage3_exclusive/windows_publication.json"
    output.write_text(json.dumps({"published_selected_sha256":d["deployed_weights_sha256"],"file_sha256":hashes},indent=2)+"\n")
    copy(output,WIN/output.relative_to(ROOT))
    print("Published WSL stage-3 receipt and verified selected weights for Windows scoring",flush=True)
if __name__=="__main__":main()

