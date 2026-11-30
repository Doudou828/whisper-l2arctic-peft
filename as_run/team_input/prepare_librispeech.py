#!/usr/bin/env python3
"""
Automated LibriSpeech Fetcher & Manifest Generator (Seed: 18781)
Project: Parameter-efficient adaptation of Whisper to accented speech with continual learning.

Features:
- Stream-downloads only required subsets from Hugging Face (no 60GB full dataset download needed!)
- Deterministic Replay Buffer: Exactly 1,000 utterances sampled from train.100 with seed=18781 (~1.5h, ~80MB)
- Test-Clean: Exactly 2,620 utterances for evaluating catastrophic forgetting (~340MB)
- Dev-Clean: Exactly 2,703 utterances for validation & Pareto hyperparameter tuning (~330MB)
- Saves audio locally as 16kHz lossless FLAC to prevent network timeout during training
- Generates standard JSONL manifests matching L2-ARCTIC format for seamless DataLoader integration.
"""

import os
import sys
import json
import argparse
from pathlib import Path

def check_dependencies():
    """Verify required libraries are installed before running downloads."""
    missing = []
    try:
        import datasets
    except ImportError:
        missing.append("datasets")
    try:
        import soundfile
    except ImportError:
        missing.append("soundfile")
    
    if missing:
        print("\n[ERROR] Missing required libraries: " + ", ".join(missing))
        print("Please install them with:")
        print(f"    pip install {' '.join(missing)}\n")
        sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    # Graceful fallback if tqdm is not installed
    def tqdm(iterable, **kwargs):
        desc = kwargs.get('desc', 'Processing')
        total = kwargs.get('total', None)
        for i, item in enumerate(iterable):
            if i % 100 == 0:
                print(f"[{desc}] {i}/{total if total else '?'}")
            yield item

RANDOM_SEED = 18781
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
LIBRI_AUDIO_ROOT = PROJECT_ROOT / "librispeech"


def safe_load_dataset(split_candidates, streaming=False):
    """
    Robust dataset loader supporting both modern namespaced repo ('openslr/librispeech_asr')
    and legacy shorthand ('librispeech_asr'), with split alias resolution.
    """
    from datasets import load_dataset
    dataset_names = ["openslr/librispeech_asr", "librispeech_asr"]
    last_err = None

    for d_name in dataset_names:
        for split in split_candidates:
            try:
                ds = load_dataset(d_name, "clean", split=split, streaming=streaming)
                return ds, split
            except Exception as e:
                last_err = e
                continue

    raise RuntimeError(
        f"Failed to load LibriSpeech with split candidates {split_candidates}. "
        f"Last error: {last_err}"
    )


def disable_audio_decoding(dataset):
    """
    Disable automatic audio decoding in HuggingFace datasets to avoid
    the external 'torchcodec' requirement and drastically speed up downloads.
    """
    from datasets import Audio
    try:
        dataset = dataset.cast_column("audio", Audio(decode=False))
    except Exception:
        pass
    if hasattr(dataset, "decode"):
        try:
            dataset = dataset.decode(False)
        except Exception:
            pass
    return dataset


def prepare_replay_buffer(num_samples: int = 1000):
    """
    Stream exactly `num_samples` from train clean 100 without downloading the full archive.
    """
    import soundfile as sf
    import shutil

    out_audio_dir = LIBRI_AUDIO_ROOT / "replay_1000"
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / "manifest_librispeech_replay_1000.jsonl"

    print(f"\n---> [1/3] Streaming Replay Buffer ({num_samples} samples, seed={RANDOM_SEED})...")

    ds, matched_split = safe_load_dataset(["train.100", "train.clean.100"], streaming=True)
    print(f"     Connected to split: '{matched_split}'")

    ds = disable_audio_decoding(ds)

    # Shuffle stream deterministically with fixed buffer
    ds = ds.shuffle(seed=RANDOM_SEED, buffer_size=2048)

    items = []
    total_duration = 0.0

    with open(manifest_path, "w", encoding="utf-8") as f_out:
        pbar = tqdm(ds.take(num_samples), total=num_samples, desc="Replay Buffer")
        for i, sample in enumerate(pbar):
            sample_id = sample["id"]
            audio_info = sample["audio"]
            text = sample["text"]

            # Save lossless 16kHz FLAC file directly from bytes or path
            filename = f"{sample_id}.flac"
            file_path = out_audio_dir / filename

            if isinstance(audio_info, dict) and audio_info.get("bytes"):
                with open(file_path, "wb") as f_audio:
                    f_audio.write(audio_info["bytes"])
            elif isinstance(audio_info, dict) and audio_info.get("path"):
                shutil.copy(audio_info["path"], str(file_path))
            elif isinstance(audio_info, dict) and "array" in audio_info:
                sf.write(str(file_path), audio_info["array"], audio_info["sampling_rate"], format="FLAC")
            else:
                raise RuntimeError(f"Unexpected audio format in sample {sample_id}")

            # Read audio duration from FLAC header
            try:
                info = sf.info(str(file_path))
                dur = info.duration
            except Exception:
                dur = 0.0
            total_duration += dur

            rel_audio_path = str(file_path.relative_to(PROJECT_ROOT))
            entry = {
                "id": f"libri_{sample_id}",
                "audio": rel_audio_path,
                "text": text,
                "duration": round(dur, 3),
                "speaker_id": str(sample.get("speaker_id", "unknown")),
                "chapter_id": str(sample.get("chapter_id", "unknown")),
                "domain": "native_english",
                "source": "librispeech_clean_replay"
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            items.append(entry)

    print(f"✓ Replay Buffer ready: {len(items)} samples ({total_duration/3600.0:.2f} hrs) saved to {manifest_path}")


def prepare_subset(split_candidates: list, local_name: str, manifest_filename: str):
    """
    Download and prepare test-clean or dev-clean.
    """
    import soundfile as sf
    import shutil

    out_audio_dir = LIBRI_AUDIO_ROOT / local_name
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / manifest_filename

    print(f"\n---> Preparing {local_name}...")

    # Load in streaming mode to stream raw bytes without decoding
    ds, matched_split = safe_load_dataset(split_candidates, streaming=True)
    print(f"     Connected to split: '{matched_split}'")

    ds = disable_audio_decoding(ds)

    # Known sample counts for progress display
    known_counts = {"test-clean": 2620, "dev-clean": 2703}
    expected_count = known_counts.get(local_name, None)

    items = []
    total_duration = 0.0

    with open(manifest_path, "w", encoding="utf-8") as f_out:
        pbar = tqdm(ds, total=expected_count, desc=local_name)
        for sample in pbar:
            sample_id = sample["id"]
            audio_info = sample["audio"]
            text = sample["text"]

            filename = f"{sample_id}.flac"
            file_path = out_audio_dir / filename

            if isinstance(audio_info, dict) and audio_info.get("bytes"):
                with open(file_path, "wb") as f_audio:
                    f_audio.write(audio_info["bytes"])
            elif isinstance(audio_info, dict) and audio_info.get("path"):
                shutil.copy(audio_info["path"], str(file_path))
            elif isinstance(audio_info, dict) and "array" in audio_info:
                sf.write(str(file_path), audio_info["array"], audio_info["sampling_rate"], format="FLAC")
            else:
                raise RuntimeError(f"Unexpected audio format in sample {sample_id}")

            try:
                info = sf.info(str(file_path))
                dur = info.duration
            except Exception:
                dur = 0.0
            total_duration += dur

            rel_audio_path = str(file_path.relative_to(PROJECT_ROOT))
            entry = {
                "id": f"libri_{sample_id}",
                "audio": rel_audio_path,
                "text": text,
                "duration": round(dur, 3),
                "speaker_id": str(sample.get("speaker_id", "unknown")),
                "chapter_id": str(sample.get("chapter_id", "unknown")),
                "domain": "native_english",
                "source": f"librispeech_{local_name}"
            }
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            items.append(entry)

    print(f"✓ {local_name} ready: {len(items)} samples ({total_duration/3600.0:.2f} hrs) saved to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Download and prepare LibriSpeech subsets for Continual Learning.")
    parser.add_argument(
        "--subsets", 
        nargs="+", 
        default=["replay", "test", "val"], 
        choices=["replay", "test", "val", "all"],
        help="Subsets to prepare (default: replay, test, val)"
    )
    parser.add_argument(
        "--replay-samples", 
        type=int, 
        default=1000, 
        help="Number of samples to draw for replay buffer (default: 1000)"
    )
    args = parser.parse_args()

    check_dependencies()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LIBRI_AUDIO_ROOT.mkdir(parents=True, exist_ok=True)

    chosen = set(args.subsets)
    if "all" in chosen:
        chosen = {"replay", "test", "val"}

    print("=================================================================")
    print(f"  LibriSpeech Automation Suite (Seed: {RANDOM_SEED})")
    print(f"  Target Subsets: {sorted(list(chosen))}")
    print("=================================================================")

    if "replay" in chosen:
        prepare_replay_buffer(num_samples=args.replay_samples)

    if "test" in chosen:
        prepare_subset(
            split_candidates=["test", "test.clean"],
            local_name="test-clean",
            manifest_filename="manifest_librispeech_test_clean.jsonl"
        )

    if "val" in chosen:
        prepare_subset(
            split_candidates=["validation", "validation.clean", "dev.clean"],
            local_name="dev-clean",
            manifest_filename="manifest_librispeech_dev_clean.jsonl"
        )

    print("\n=================================================================")
    print("  All requested LibriSpeech subsets have been prepared successfully!")
    print(f"  Audio directory : {LIBRI_AUDIO_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"  Manifests dir   : {DATA_DIR.relative_to(PROJECT_ROOT)}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
