#!/usr/bin/env python3
"""
In-place resampling of L2-ARCTIC wavs (44.1 kHz) to 16 kHz mono PCM16.

File paths are kept identical, so the team's manifests (data/manifest_*.jsonl)
stay valid. Loaders that resample when sr != 16000 keep working (they just
become a no-op).

Usage (from project root):
    python3 scripts/resample_l2arctic.py --manifests data/manifest_train.jsonl data/manifest_val.jsonl data/manifest_test.jsonl
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16000


def convert(path: str):
    try:
        info = sf.info(path)
        if info.samplerate == TARGET_SR and info.channels == 1:
            return path, "skip", info.duration
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        g = np.gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        tmp = path + ".tmp.wav"
        sf.write(tmp, audio, TARGET_SR, subtype="PCM_16")
        os.replace(tmp, path)
        return path, "ok", len(audio) / TARGET_SR
    except Exception as e:  # noqa: BLE001
        return path, f"error: {e}", 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    paths = []
    for m in args.manifests:
        with open(m, encoding="utf-8") as f:
            paths += [json.loads(line)["audio"] for line in f]
    paths = sorted(set(paths))
    print(f"{len(paths)} files, {args.workers} workers")

    counts, errors, total = {"ok": 0, "skip": 0}, [], 0.0
    with Pool(args.workers) as pool:
        for i, (p, status, dur) in enumerate(pool.imap_unordered(convert, paths, chunksize=32), 1):
            if status in counts:
                counts[status] += 1
                total += dur
            else:
                errors.append((p, status))
            if i % 2000 == 0:
                print(f"  {i}/{len(paths)}", flush=True)

    print(f"done: converted={counts['ok']} already_16k={counts['skip']} errors={len(errors)} "
          f"total={total / 3600:.2f} h")
    for p, s in errors[:20]:
        print("  ", p, s)


if __name__ == "__main__":
    main()
