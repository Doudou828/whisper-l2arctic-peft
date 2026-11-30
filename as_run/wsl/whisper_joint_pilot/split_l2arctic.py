#!/usr/bin/env python3
"""
Dataset Partitioning Script for L2-ARCTIC (Seed: 18781)
Project: Parameter-efficient adaptation of Whisper to accented speech with continual learning.

This script implements a speaker-disjoint, accent-stratified, and gender-balanced
split of the L2-ARCTIC corpus into Train (50%), Validation (25%), and Test (25%).
"""

import json
import wave
from pathlib import Path

# Seed used for stratified assignment
RANDOM_SEED = 18781

# Complete metadata for 24 speakers in L2-ARCTIC v5.0
SPEAKERS_META = {
    # Arabic (2M, 2F)
    'ABA': {'accent': 'Arabic', 'gender': 'M'},
    'YBAA': {'accent': 'Arabic', 'gender': 'M'},
    'SKA': {'accent': 'Arabic', 'gender': 'F'},
    'ZHAA': {'accent': 'Arabic', 'gender': 'F'},
    # Mandarin Chinese (2M, 2F)
    'BWC': {'accent': 'Mandarin', 'gender': 'M'},
    'TXHC': {'accent': 'Mandarin', 'gender': 'M'},
    'LXC': {'accent': 'Mandarin', 'gender': 'F'},
    'NCC': {'accent': 'Mandarin', 'gender': 'F'},
    # Hindi (2M, 2F)
    'ASI': {'accent': 'Hindi', 'gender': 'M'},
    'RRBI': {'accent': 'Hindi', 'gender': 'M'},
    'SVBI': {'accent': 'Hindi', 'gender': 'F'},
    'TNI': {'accent': 'Hindi', 'gender': 'F'},
    # Korean (2M, 2F)
    'HKK': {'accent': 'Korean', 'gender': 'M'},
    'YKWK': {'accent': 'Korean', 'gender': 'M'},
    'HJK': {'accent': 'Korean', 'gender': 'F'},
    'YDCK': {'accent': 'Korean', 'gender': 'F'},
    # Spanish (2M, 2F)
    'EBVS': {'accent': 'Spanish', 'gender': 'M'},
    'ERMS': {'accent': 'Spanish', 'gender': 'M'},
    'MBMPS': {'accent': 'Spanish', 'gender': 'F'},
    'NJS': {'accent': 'Spanish', 'gender': 'F'},
    # Vietnamese (2M, 2F)
    'HQTV': {'accent': 'Vietnamese', 'gender': 'M'},
    'TLV': {'accent': 'Vietnamese', 'gender': 'M'},
    'PNV': {'accent': 'Vietnamese', 'gender': 'F'},
    'THV': {'accent': 'Vietnamese', 'gender': 'F'},
}

# Speaker assignments derived under Seed 18781
SPLIT_SPEAKERS = {
    'train': [
        'EBVS', 'HKK', 'HQTV', 'LXC', 'NJS', 'RRBI', 
        'SVBI', 'THV', 'TXHC', 'YBAA', 'YDCK', 'ZHAA'
    ],
    'val': [
        'ABA', 'ERMS', 'NCC', 'PNV', 'TNI', 'YKWK'
    ],
    'test': [
        'ASI', 'BWC', 'HJK', 'MBMPS', 'SKA', 'TLV'
    ]
}


def get_audio_duration(file_path: Path) -> float:
    """Read duration directly from WAV header without external heavy dependencies."""
    try:
        with wave.open(str(file_path), 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate)
    except Exception:
        return 0.0


def build_manifests(data_root: str = "l2arctic_release_v5.0", output_dir: str = "data"):
    data_dir = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_stats = {}

    for split_name, spk_list in SPLIT_SPEAKERS.items():
        manifest_file = out_dir / f"manifest_{split_name}.jsonl"
        items = []
        total_duration = 0.0

        for spk in sorted(spk_list):
            spk_dir = data_dir / spk
            wav_dir = spk_dir / "wav"
            txt_dir = spk_dir / "transcript"

            if not wav_dir.exists() or not txt_dir.exists():
                print(f"[ERROR] Missing wav or transcript directory for speaker: {spk} at {spk_dir}")
                continue

            for wav_file in sorted(wav_dir.glob("*.wav")):
                txt_file = txt_dir / f"{wav_file.stem}.txt"
                if not txt_file.exists():
                    print(f"[WARNING] Transcript missing for {wav_file}")
                    continue

                with open(txt_file, "r", encoding="utf-8") as f:
                    text = f.read().strip()

                dur = get_audio_duration(wav_file)
                total_duration += dur

                rel_audio_path = str(wav_file.relative_to(Path.cwd())) if wav_file.is_absolute() else str(wav_file)
                items.append({
                    "id": f"{spk}_{wav_file.stem}",
                    "audio": rel_audio_path,
                    "text": text,
                    "duration": round(dur, 3),
                    "speaker_id": spk,
                    "accent": SPEAKERS_META[spk]["accent"],
                    "gender": SPEAKERS_META[spk]["gender"]
                })

        with open(manifest_file, "w", encoding="utf-8") as f_out:
            for item in items:
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

        summary_stats[split_name] = {
            "num_speakers": len(spk_list),
            "speakers": sorted(spk_list),
            "num_utterances": len(items),
            "total_duration_hours": round(total_duration / 3600.0, 2),
            "total_duration_seconds": round(total_duration, 1)
        }

        print(f"[{split_name.upper()}] Generated {len(items)} items ({total_duration / 3600.0:.2f} hrs) -> {manifest_file}")

    # Write summary metadata
    summary_path = out_dir / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "seed": RANDOM_SEED,
            "splits": summary_stats,
            "speaker_meta": SPEAKERS_META
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved split summary to {summary_path}")


if __name__ == "__main__":
    build_manifests()
