"""Freeze speaker-stratified data fractions and accent cohorts from canonical L2 rows."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "followup_18781"
SEED = 18781
PAIRS = (("Arabic", "Hindi"), ("Korean", "Mandarin"), ("Spanish", "Vietnamese"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(name, content):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen file differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=OUT, delete=False) as handle:
        staging = Path(handle.name)
        handle.write(content)
    staging.replace(path)


def stats(rows):
    return {"count": len(rows), "audio_hours": sum(r["duration"] for r in rows) / 3600,
            "speakers": dict(sorted(Counter(r["speaker_id"] for r in rows).items())),
            "prompt_count": len({r["id"].split("_", 1)[1] for r in rows}),
            "sorted_ids_sha256": sha("\n".join(sorted(r["id"] for r in rows)).encode())}


def main():
    OUT.mkdir(exist_ok=True)
    canonical, original, hashes = {}, {}, {}
    for split, n in (("train", 9411), ("val", 1007), ("test", 1011)):
        source = DATA / f"manifest_{split}_dual.jsonl"
        content = source.read_bytes()
        lines = content.splitlines(keepends=True)
        rows = [json.loads(line) for line in lines]
        if len(rows) != n or len({r["id"] for r in rows}) != n:
            raise ValueError(f"Canonical {split} has unexpected rows")
        if {r["accent"] for r in rows} != {a for pair in PAIRS for a in pair}:
            raise ValueError(f"Unexpected accents in {split}")
        canonical[split] = rows
        original.update({r["id"]: line for r, line in zip(rows, lines)})
        hashes[split] = sha(content)
    for attr in ("speaker_id", "id", "prompt"):
        groups = [{r[attr] if attr != "prompt" else r["id"].split("_", 1)[1] for r in rows}
                  for rows in canonical.values()]
        if any(a & b for a, b in itertools.combinations(groups, 2)):
            raise ValueError(f"Canonical split overlaps on {attr}")
    recorded = {}
    def output(name, rows):
        content = b"".join(original[r["id"]] for r in rows)
        save(name + ".jsonl", content)
        recorded[name] = {**stats(rows), "manifest_sha256": sha(content)}
    by_speaker = defaultdict(list)
    for r in canonical["train"]:
        by_speaker[r["speaker_id"]].append(r["id"])
    for spk, ids in by_speaker.items():
        ids.sort(key=lambda rid: (sha(f"{SEED}\t{spk}\t{rid}".encode()), rid))
    previous = set()
    for pct in (10, 30, 100):
        chosen = {rid for ids in by_speaker.values() for rid in ids[:(len(ids)*pct+50)//100]}
        if not previous < chosen:
            raise ValueError(f"Fractions fail strict nesting at {pct}%")
        previous = chosen
        output(f"train_{pct:03d}", [r for r in canonical["train"] if r["id"] in chosen])
    if recorded["train_100"]["manifest_sha256"] != hashes["train"]:
        raise ValueError("The 100% corpus must match canonical bytes")
    for i, pair in enumerate(PAIRS, start=1):
        for split, rows in canonical.items():
            output(f"stage{i}_{split}", [r for r in rows if r["accent"] in pair])
    spec = {"seed": SEED, "canonical_sha256": hashes, "manifests": recorded,
            "fraction_rule": "Within each canonical training speaker, sort by SHA256 of UTF-8 seed<TAB>speaker<TAB>recording_id then recording ID. Take nearest integer half-up of N times the fraction and restore canonical manifest order. All methods use the same IDs.",
            "stage_accents": dict(enumerate(PAIRS, start=1)),
            "stage_rule": "Pairs follow alphabetical accent order, fixed before stage training. Each stage uses only its own target train manifest. Across stages prompts repeat within a canonical partition. Across train/val/test speakers, recording IDs and prompts are disjoint.",
            "stage_evaluation": {"timepoints": [0, 1, 2, 3],
                                 "target_validation": [f"stage{i}_val.jsonl" for i in (1, 2, 3)],
                                 "target_test": [f"stage{i}_test.jsonl" for i in (1, 2, 3)],
                                 "source_validation": ["../manifest_librispeech_dev_clean.jsonl", "../manifest_librispeech_dev_other.jsonl"],
                                 "source_test": ["../manifest_librispeech_test_clean.jsonl", "../manifest_librispeech_test_other.jsonl"],
                                 "aggregation": "Decode all three groups at baseline and after each stage, including future groups. Report corpus WER per group and over all groups by summing error/word counts; preserve held-out test for frozen recipes."}}
    save("protocol.json", (json.dumps(spec, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({k:v["count"] for k,v in recorded.items()}, indent=2))


if __name__ == "__main__":
    main()

