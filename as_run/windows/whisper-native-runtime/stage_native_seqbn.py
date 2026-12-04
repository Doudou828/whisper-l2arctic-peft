"""Stage the selected stage-1 SeqBn deployment and verify its file hashes on Windows."""
import hashlib
import json
from pathlib import Path
import shutil

SRC=Path(r"\\wsl.localhost\Ubuntu-Recovered\home\dfli\18781\whisper_joint_pilot")
DST=Path(__file__).resolve().parent/"project"
REL=Path("runs/sequential_encoder_adapter_18781")


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def copy_verified(source,dest,expected=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if expected is None:expected=sha(source)
    if dest.is_file() and sha(dest)==expected:return
    tmp=dest.with_name(dest.name+".seqbn-copying")
    shutil.copyfile(source,tmp)
    if sha(tmp)!=expected:raise RuntimeError(f"Checksum failed: {dest}")
    tmp.replace(dest)
    print(dest.relative_to(DST),flush=True)


def main():
    selected=json.loads((SRC/REL/"stage1/deployment.json").read_text(encoding="utf-8"))
    assert selected["stage"]==1 and selected["kind"]=="adapter"
    epoch=next(e["epoch"] for e in selected["validation"] if e["step"]==selected["best_step"])
    assert epoch>0
    for name in ("frozen_protocol.json","expected_lora_order_sha256.json"):
        copy_verified(SRC/REL/name,DST/REL/name)
    # Use the concrete immutable WSL directory and materialize 'best' as ordinary Windows files.
    for name,h in selected["selected_checkpoint_hashes"].items():
        copy_verified(SRC/REL/"stage1"/f"epoch{epoch}"/name,DST/selected["checkpoint"]/name,h)
    copy_verified(SRC/REL/"stage1/deployment.json",DST/REL/"stage1/deployment.json")
    print("SeqBn continuation inputs verified.",flush=True)


if __name__=="__main__":
    main()

