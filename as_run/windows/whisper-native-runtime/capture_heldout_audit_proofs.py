"""Preserve the two independent CPU auditors and normalize project paths in their output."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

RUNTIME=Path(__file__).resolve().parent
PROJECT=RUNTIME/"project"
OUTPUT=RUNTIME/"standalone_heldout_audits"
TEMP=Path(tempfile.gettempdir())
PROOFS=("whisper18781-independent-source-formal.json","whisper18781-independent-target-formal.json","whisper18781-independent-target-primary.json")
PROGRAMS=("whisper18781_independent_primary.py","whisper18781_independent_source.py","whisper18781_official_score_crosscheck.py")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def relative(value):
    if isinstance(value,dict):
        return {k:relative(v) for k,v in value.items()}
    if isinstance(value,list):
        return [relative(v) for v in value]
    if isinstance(value,str) and Path(value).is_absolute():
        return Path(value).relative_to(PROJECT).as_posix()
    return value


def save(path, value):
    temp=path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(value,indent=2)+"\n").encode())
    temp.replace(path)


def main():
    (OUTPUT/"originals").mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in PROOFS:
        source=TEMP/name
        data=relative(json.loads(source.read_bytes()))
        if "source-formal" in name:
            assert len(data["scores"])==9 and data["draws"]==5000 and data["seed"]==18781
            for entry in data["scores"].values():
                for ds in ("libri_test_clean","libri_test_other"):
                    m=entry[ds]
                    assert sha(PROJECT/m["path"]/(ds+".predictions.jsonl"))==m["predictions_sha256"]
        else:
            scores=data.get("scores",data)
            assert len(scores)==8
            for m in scores.values():
                assert sha(PROJECT/m["path"]/"l2_test_dual.predictions.jsonl")==m["prediction_sha256"]
                if "target-formal" in name:
                    assert all(m[k]==0 for k in ("raw_mismatches","normalized_mismatches","utterance_error_mismatches"))
        target=OUTPUT/name
        save(target,data)
        shutil.copy2(source,OUTPUT/"originals"/name)
        hashes[name]={"original_sha256":sha(source),"portable_sha256":sha(target)}
    for name in PROGRAMS:
        shutil.copy2(TEMP/name,OUTPUT/name)
        hashes[name]={"original_sha256":sha(TEMP/name),"portable_sha256":sha(OUTPUT/name)}
    save(OUTPUT/"receipt.json",{"base_and_eight_heldout_source_prediction_rows":9*(2620+2939),
         "paired_early_and_formal_target_rows":8088,"portable_paths_relative_to":"Whisper experiment project root",
         "original_and_portable":hashes})
    print(OUTPUT)


if __name__=="__main__":
    main()
