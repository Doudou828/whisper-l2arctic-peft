"""Publish a verified full-FT or soft-prompt stage into another prepared project."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/sequential_sft_prompt_18781")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def relative(value):
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or ":" in str(path) or not path.parts:
        raise ValueError(f"Invalid project-relative path {value}")
    return Path(*path.parts)


def publish_file(source, destination):
    previous = sha(source)
    if destination.exists():
        if sha(destination) != previous:
            raise ValueError(f"Different destination file at {destination}")
        return previous
    destination.parent.mkdir(exist_ok=True, parents=True)
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=destination.name+".", suffix=".tmp")
    temp = Path(temporary)
    try:
        with os.fdopen(fd,"wb") as out, source.open("rb") as incoming:
            shutil.copyfileobj(incoming,out,2**20)
            out.flush()
            os.fsync(out.fileno())
        if sha(temp) != previous:
            raise ValueError(f"Source changed during transfer: {source}")
        os.link(temp,destination)
        return previous
    finally:
        temp.unlink(missing_ok=True)


def transfer(source, destination, method, stage):
    source, destination = source.resolve(), destination.resolve()
    if source == destination:
        raise ValueError("Source and destination must be different project directories")
    stage_dir = RUN/method/f"stage{stage}"
    receipt = stage_dir/"deployment.json"
    deployment = load(source/receipt)
    if (deployment["method"],deployment["stage"]) != (method,stage):
        raise ValueError("Incorrect source deployment")
    predecessor = RUN/method/f"stage{stage-1}"/"deployment.json" if stage>1 else RUN/"stage0.json"
    incoming = load(destination/predecessor)
    if incoming["deployed_weights_sha256"] != deployment["incoming_weights_sha256"]:
        raise ValueError("Destination predecessor differs from the source stage input")
    if incoming["kind"] == "base":
        incoming_weights = destination/"models/whisper-small/model.safetensors"
    else:
        filename = "model.safetensors" if incoming["kind"]=="full" else "soft_prompt.safetensors"
        incoming_weights = destination/relative(incoming["checkpoint"])/filename
    if sha(incoming_weights) != incoming["deployed_weights_sha256"]:
        raise ValueError("Destination predecessor weights failed their hash check")
    attempt = relative(deployment["attempt"])
    if attempt.parent != stage_dir/"attempts" or load(source/attempt/"fit_summary.json") != deployment:
        raise ValueError("Selected stage attempt and deployment disagree")
    items = {p.relative_to(source) for p in (source/attempt).rglob("*")
             if p.is_file() and "checkpoints" not in p.relative_to(source/attempt).parts
             and p.suffix in {".json",".jsonl"}}
    if [row["epoch"] for row in deployment["validation"]] != [0,1,2,3]:
        raise ValueError("The deployed full/prompt stage is missing a candidate")
    for candidate in deployment["validation"]:
        predictions = relative(candidate["predictions"])
        if predictions not in items:
            raise ValueError("A stage candidate is missing its validation predictions")
        with (source/predictions).open(encoding="utf-8") as stream:
            if sum(1 for _ in stream) != candidate["utterances"]:
                raise ValueError(f"Incomplete candidate predictions at {predictions}")
    if deployment["checkpoint"]:
        selected = relative(deployment["checkpoint"])
        filename = "model.safetensors" if deployment["kind"]=="full" else "soft_prompt.safetensors"
        if sha(source/selected/filename) != deployment["deployed_weights_sha256"]:
            raise ValueError("Selected checkpoint hash mismatch")
        items.update(p.relative_to(source) for p in (source/selected).rglob("*") if p.is_file())
    else:
        if sha(destination/"models/whisper-small/model.safetensors") != deployment["deployed_weights_sha256"]:
            raise ValueError("Inconsistent unadapted destination weights")
    control = RUN/"wsl_stage3_exclusive"
    if method=="sft" and stage==3:
        for name in ("started.json","qualification.json","continue.json"):
            if (source/control/name).is_file():
                items.add(control/name)
    (destination/stage_dir).mkdir(parents=True,exist_ok=True)
    with FileLock(str(destination/stage_dir/".stage-transfer.lock")):
        hashes = {p.as_posix():publish_file(source/p,destination/p) for p in sorted(items)}
        hashes[receipt.as_posix()] = publish_file(source/receipt,destination/receipt)
        print(json.dumps({"stage":stage,"method":method,"selected_weights_sha256":deployment["deployed_weights_sha256"],
                          "file_sha256":hashes}, indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("sft","prompt"))
    parser.add_argument("stage",type=int,choices=(1,2,3))
    parser.add_argument("--source-project",type=Path,default=ROOT)
    parser.add_argument("--destination-project",type=Path,required=True)
    args=parser.parse_args()
    transfer(args.source_project,args.destination_project,args.method,args.stage)
