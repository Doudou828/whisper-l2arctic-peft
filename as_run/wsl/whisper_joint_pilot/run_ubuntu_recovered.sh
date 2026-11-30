#!/usr/bin/env bash
# From Ubuntu-Recovered: bash run_ubuntu_recovered.sh [--l2-zip /absolute/file.zip]
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")" && pwd)
course=${COURSE_ROOT:-/home/dfli/18781}
python=${PYTHON:-python3}
archive=""
libri=""
while (($#)); do
    case "$1" in
        --l2-zip) archive=$(realpath -e -- "${2:?missing ZIP path}"); shift 2 ;;
        --librispeech-root) libri=$(realpath -e -- "${2:?missing LibriSpeech directory}"); shift 2 ;;
        -h|--help) echo "Usage: bash $0 [--l2-zip FILE] [--librispeech-root DIR] [-- PILOT_OPTIONS]"; exit 0 ;;
        --) shift; break ;;
        *) echo "Unexpected launcher argument: $1" >&2; exit 2 ;;
    esac
done
cd "$project"
[[ -f scripts/run_joint_pilot.py && -f split_l2arctic.py ]] || { echo "Extract the complete pilot package first." >&2; exit 1; }
[[ "$project" != "$(realpath -m -- "$course")" ]] || { echo "Extract the pilot into its own directory under $course." >&2; exit 1; }
mkdir -p .pilot-cache data
exec 9>.pilot-cache/launch.lock
flock -n 9 || { echo "Another pilot launcher is already running." >&2; exit 1; }
export PYTHONUNBUFFERED=1
if [[ -x .pilot-venv/bin/python ]]; then python="$project/.pilot-venv/bin/python"; fi
need_env() {
    if [[ "$python" != "$project/.pilot-venv/bin/python" ]]; then
        "$python" -m venv --system-site-packages .pilot-venv
        python="$project/.pilot-venv/bin/python"
    fi
}
release=l2arctic_release_v5.0
# Reuse a complete existing raw release (raw 44.1 kHz and converted 16 kHz are supported).
valid_l2() {
    "$python" - "$1" <<'PY'
from pathlib import Path
import sys
from split_l2arctic import SPEAKERS_META
p=Path(sys.argv[1])
sys.exit(not ((p/'PROMPTS').is_file() and all(any((p/s/'wav').glob('*.wav')) and
         any((p/s/'transcript').glob('*.txt')) for s in SPEAKERS_META)))
PY
}
# Use canonical prepared L2 manifests already staged only when their audio paths still resolve.
manifest_ok() {
    "$python" - "$1" "$2" "$course" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
course=Path(sys.argv[3])
external=not p.is_file()
source=course/p if external else p
if not source.is_file(): sys.exit(1)
try:
    rows=[json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    if external:
        for r in rows: r['audio']=str((course/r['audio']).resolve())
    ok=(len(rows)==int(sys.argv[2])==len({r['id'] for r in rows}) and
        all(r['text'].strip() and r['duration']>0 and Path(r['audio']).is_file() for r in rows))
except (ValueError,KeyError,TypeError): ok=False
if ok and external:
    temp=p.with_suffix('.pending')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    temp.replace(p)
sys.exit(not ok)
PY
}
if ! valid_l2 "$release"; then
    if [[ -e "$release" || -L "$release" ]]; then
        echo "$project/$release is incomplete. Move it aside or supply a complete release there." >&2; exit 1
    fi
    if valid_l2 "$course/$release"; then
        ln -s -- "$course/$release" "$release"
    else
        if [[ -z "$archive" ]]; then
            for f in "$course/$release.zip" "$project/$release.zip" "$project/.pilot-cache/$release.zip" "/mnt/c/Users/Dongfeng Li/Downloads/$release.zip"; do
                if [[ -f "$f" ]]; then archive="$f"; break; fi
            done
        fi
        if [[ -z "$archive" ]]; then
            archive="$project/.pilot-cache/$release.zip"
            if ! "$python" -c 'import gdown'; then need_env; "$python" -m pip install 'gdown>=5,<7'; fi
            "$python" -m gdown --continue 'https://drive.google.com/uc?id=1ciCw_ttbw7a9r7d5DZzTJwoZq5rQB3TA' -O "$archive.partial"
            [[ $(stat -c%s "$archive.partial") == 7515454814 ]] || { echo "Incomplete team ZIP. Supply --l2-zip FILE." >&2; exit 1; }
            mv -- "$archive.partial" "$archive"
        fi
        "$python" - "$archive" "$release" <<'PY'
# Canonicalize only speaker waveforms, transcripts, and PROMPTS into a private staging tree.
# Reading every copied ZIP entry also verifies its CRC, including nested speaker archives.
import contextlib, re, shutil, sys, tarfile, tempfile, zipfile
from pathlib import Path, PurePosixPath
from split_l2arctic import SPEAKERS_META
archive, dest=map(Path, sys.argv[1:])
if not zipfile.is_zipfile(archive): raise SystemExit(f"Invalid L2-ARCTIC ZIP: {archive}")
def restore(path, out, inherited=None, level=0):
if level>4: raise ValueError("Unexpected archive nesting depth")
with contextlib.ExitStack() as stack:
    if zipfile.is_zipfile(path):
        z=stack.enter_context(zipfile.ZipFile(path))
        entries=((x.filename,lambda x=x:z.open(x)) for x in z.infolist() if not x.is_dir())
    else:
        t=stack.enter_context(tarfile.open(path,"r:*"))
        entries=((x.name,lambda x=x:t.extractfile(x)) for x in t if x.isfile())
    for name, op in entries:
        parts=PurePosixPath(name.replace("\\","/")).parts
        if not parts or "__MACOSX" in parts: continue
        base=parts[-1]
        if base.startswith("."): continue
        speaker=next((x for x in reversed(parts[:-1]) if x in SPEAKERS_META),inherited)
        if base.lower().endswith((".zip",".tar.gz",".tgz",".tar",".tar.bz2",".tar.xz")):
            hint=base.split(".")[0]
            with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
                nested=Path(scratch)/"nested.archive"
                with op() as f, nested.open("wb") as w: shutil.copyfileobj(f,w)
                restore(nested,out,hint if hint in SPEAKERS_META else speaker,level+1)
            continue
        if base=="PROMPTS": target=out/"PROMPTS"
        elif speaker and len(parts)>=2 and ((parts[-2]=="wav" and re.fullmatch(r"arctic_[ab]\d+\.wav",base)) or
                                              (parts[-2]=="transcript" and re.fullmatch(r"arctic_[ab]\d+\.txt",base))):
            target=out/speaker/parts[-2]/base
        else: continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            with op() as f:
                if target.read_bytes()!=f.read(): raise ValueError(f"Conflicting archive copies of {target.name}")
        else:
            with op() as f, target.open("xb") as w: shutil.copyfileobj(f,w)
with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
out=Path(stage)/"corpus"
restore(archive,out)
if not (out/"PROMPTS").is_file() or any(not any((out/s/"wav").glob("*.wav")) or
    not any((out/s/"transcript").glob("*.txt")) for s in SPEAKERS_META):
    raise SystemExit("Could not reconstruct PROMPTS plus all 24 speaker waveform/transcript directories.")
out.rename(dest)
PY
    fi
fi
"$python" split_l2arctic.py
"$python" split_l2arctic_dual.py
needed=()
manifest_ok data/manifest_librispeech_replay_1000.jsonl 1000 || needed+=(replay)
manifest_ok data/manifest_librispeech_test_clean.jsonl 2620 || needed+=(test)
manifest_ok data/manifest_librispeech_dev_clean.jsonl 2703 || needed+=(val)
manifest_ok data/manifest_librispeech_dev_other.jsonl 2864 || needed+=(dev-other)
if ((${#needed[@]})); then
    if ! "$python" -c 'import datasets, soundfile'; then
        need_env
        "$python" -m pip install 'datasets>=3,<5' soundfile tqdm
    fi
    src=()
    if [[ -n "$libri" ]]; then src=(--librispeech-root "$libri"); fi
    "$python" prepare_librispeech.py --subsets "${needed[@]}" "${src[@]}"
fi
manifest_ok data/manifest_librispeech_replay_1000.jsonl 1000
manifest_ok data/manifest_librispeech_test_clean.jsonl 2620
manifest_ok data/manifest_librispeech_dev_clean.jsonl 2703
manifest_ok data/manifest_librispeech_dev_other.jsonl 2864
stack_check='import torch, transformers, peft, soundfile, numpy, scipy, jiwer, tqdm; from transformers import WhisperForConditionalGeneration; assert torch.cuda.is_available(); torch.ones(1,device="cuda").add_(1).cpu()'
if ! "$python" -c "$stack_check"; then
    need_env
    if ! "$python" -c 'import torch; torch.ones(1,device="cuda").add_(1).cpu()'; then
        "$python" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
    fi
    "$python" -m pip install -r requirements-eval.txt 'peft>=0.17,<1'
    "$python" -c "$stack_check"
fi
model=()
if [[ ! -d models/whisper-small && -d "$course/models/whisper-small" ]]; then model=(--model "$course/models/whisper-small"); fi
exec "$python" scripts/run_joint_pilot.py --seed 18781 "${model[@]}" "$@"
