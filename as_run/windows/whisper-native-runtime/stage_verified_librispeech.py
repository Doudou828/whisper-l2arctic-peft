"""Restore frozen manifest recordings from the pinned OpenSLR LibriSpeech distribution."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import zipfile

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "project"
CACHE = ROOT / "netcache" / "official-openslr-12"
SOURCE = "https://huggingface.co/datasets/openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
COUNTS = {"dev-clean":2703, "dev-other":2864, "test-clean":2620, "test-other":2939}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def aggregate(mapping):
    total = hashlib.sha256()
    for key, hashed_bytes in sorted(mapping.items()):
        total.update(key.encode() + b"\0" + hashed_bytes)
    return total.hexdigest()


def check_pcm(audio, row):
    if audio[:4] != b"fLaC" or audio[4] & 0x7f or audio[5:8] != b"\0\0\x22":
        raise ValueError("Missing FLAC streaminfo: " + row["id"])
    with sf.SoundFile(io.BytesIO(audio)) as recording:
        if (recording.channels, recording.samplerate, recording.subtype, recording.format) != (1,16000,"PCM_16","FLAC"):
            raise ValueError("Unexpected audio format: " + row["id"])
        pcm = recording.read(dtype="int16").astype("<i2", copy=False).tobytes()
        if len(pcm) != 2*recording.frames or abs(recording.frames/16000-row["duration"])>0.000501:
            raise ValueError("Duration mismatch: " + row["id"])
    if hashlib.md5(pcm).digest() != audio[26:42]:
        raise ValueError("FLAC's embedded PCM checksum differs: " + row["id"])
    return hashlib.sha256(pcm).digest(),len(pcm)//2


def install(path, audio):
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(audio)
        try:
            os.link(temp.name, path)
            return "restored", audio
        except FileExistsError:
            pass
        finally:
            Path(temp.name).unlink()
    return "already_present",path.read_bytes()


def stage(name, expected, entry, frozen):
    manifest_path = PROJECT / "data" / ("manifest_librispeech_" + name.replace("-", "_") + ".jsonl")
    archive = CACHE / (name + ".parquet")
    if digest(archive) != entry["lfs"]["oid"] or archive.stat().st_size != entry["lfs"]["size"]:
        raise ValueError("OpenSLR Git LFS SHA-256 mismatch: " + name)
    if len(expected)!=COUNTS[name] or any(k != "libri_" + Path(v["audio"]).stem for k,v in expected.items()):
        raise ValueError("Bad manifest IDs: " + name)
    target = PROJECT / "librispeech" / name
    target.mkdir(parents=True,exist_ok=True)
    files,decoded,written,present,frames = {},{},0,0,0
    same_source_bytes = 0
    for batch in pq.ParquetFile(archive, memory_map=True, pre_buffer=False).iter_batches(batch_size=4, use_threads=False):
        for record in batch.to_pylist():
            key = "libri_" + record["id"]
            row = expected[key]
            filename = record["id"] + ".flac"
            if key in files or (str(record["speaker_id"]), str(record["chapter_id"]), record["text"]) != (row["speaker_id"], row["chapter_id"],row["text"]):
                raise ValueError("Duplicate ID, speaker/chapter, or transcript mismatch: " + key)
            if Path(record["file"]).name != filename or record["audio"]["path"] != filename or row["audio"] != f"librispeech/{name}/{filename}":
                raise ValueError("Path mismatch: " + key)
            audio=record["audio"]["bytes"]
            pcm_hash, length=check_pcm(audio,row)
            action, final=install(target / filename, audio)
            if final!=audio and check_pcm(final,row) != (pcm_hash,length):
                raise ValueError("Conflicting existing audio was preserved: " + str(target/filename))
            same_source_bytes += final==audio
            files[key]=hashlib.sha256(final).digest()
            decoded[key]=pcm_hash
            written += action=="restored"
            present += action=="already_present"
            frames += length
    if set(files)!=set(expected):
        raise ValueError("Missing or extra IDs: " + name)
    manifest_hash=digest(manifest_path)
    file_hash=aggregate(files)
    if "manifest" in frozen and manifest_hash!=frozen["manifest"]:
        raise ValueError("Archived manifest hash mismatch: " + name)
    if "audio" in frozen and file_hash!=frozen["audio"]:
        raise ValueError("Archived recording hash mismatch: " + name)
    if "frames" in frozen and frames!=frozen["frames"]:
        raise ValueError("Archived PCM length mismatch: " + name)
    return dict(split=name, recordings=len(files), restored=written, preexisting=present, same_source_flac_bytes=same_source_bytes,
                exact_reference_speaker_chapter_and_path_matches=len(files), verified_embedded_pcm_md5=len(decoded),
                channels=1, sample_rate_hz=16000, bit_depth=16, pcm_frames=frames, hours=frames/57600000,
                manifest_sha256=manifest_hash, archive=entry["path"], archive_sha256=entry["lfs"]["oid"],
                id_sha256=hashlib.sha256("\n".join(sorted(files)).encode()).hexdigest(),
                sorted_id_nul_flac_sha256=file_hash, sorted_id_nul_pcm_sha256=aggregate(decoded),
                frozen_wsl_sha256_matches=True if "audio" in frozen else None)


def write_json(path,value):
    partial = path.with_name(path.name+".tmp")
    partial.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    partial.replace(path)


def main():
    manifests={}
    registry={}
    all_ids=set()
    archive=ROOT.parent/"Whisper_Proposal_Results"/"experiment-code-and-protocols.zip"
    with zipfile.ZipFile(archive) as z:
        pilot=json.load(z.open("runs/joint-pilot-18781-clean-other/pilot_config.json"))["manifests"]
        test_other=json.load(z.open("data/followup_18781/libri_test_other_provenance.json"))
        for name in COUNTS:
            relative="data/manifest_librispeech_"+name.replace("-","_")+".jsonl"
            local=(PROJECT/relative).read_bytes()
            if local!=z.read(relative):
                raise ValueError("Local manifest differs from archived manifest: "+name)
            rows=[json.loads(line) for line in local.splitlines()]
            manifests[name]={r["id"]:r for r in rows}
            if len(rows)!=len(manifests[name]) or all_ids.intersection(manifests[name]):
                raise ValueError("Duplicate recording within/between splits: "+name)
            all_ids.update(manifests[name])
    frozen={n:{} for n in COUNTS}
    for name,key in (("dev-clean","ls_dev"),("dev-other","ls_other")):
        frozen[name]={"manifest":pilot[key]["manifest_sha256"],"audio":pilot[key]["audio_sha256_by_sorted_id"]}
    frozen["test-other"]={"manifest":test_other["manifest_sha256"],"audio":test_other["sorted_id_nul_audio_sha256"],
                          "frames":test_other["total_mono_pcm_frames"]}
    entries=json.loads((CACHE/"pinned-parquet-metadata.json").read_text())
    for e in entries:
        a,b,_=e["path"].split("/")
        registry[("dev" if b=="validation" else "test")+"-"+a]=e
    reports={}
    with ThreadPoolExecutor(1) as pool:
        futures=[pool.submit(stage,n,manifests[n],registry[n],frozen[n]) for n in COUNTS]
        for future in as_completed(futures):
            r=future.result()
            name=r["split"]
            reports[name]=r
            print("Verified",name,r["recordings"],r["hours"],flush=True)
            part=name.split("-")[0]
            names=[part+"-clean",part+"-other"]
            if all(n in reports for n in names):
                write_json(ROOT/"netcache"/(part+"-ready"),{"repository":SOURCE,"revision":REVISION,"splits":[reports[n] for n in names]})
    write_json(ROOT/"libri_staging_verification.json", {"repository":SOURCE,"revision":REVISION,"globally_distinct_manifest_ids":len(all_ids),
                "corpus_hours":sum(r["hours"] for r in reports.values()),"splits":{n:reports[n] for n in COUNTS}})


if __name__=="__main__":
    main()
