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
import shutil
import tempfile
from pathlib import Path

def check_dependencies(need_datasets=True):
    """Verify required libraries are installed before running downloads."""
    missing = []
    if need_datasets:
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
EVAL_SUBSETS = {
    "test": ("test-clean", "clean", ["test", "test.clean"], 2620),
    "val": ("dev-clean", "clean", ["validation", "validation.clean", "dev.clean"], 2703),
    "dev-other": ("dev-other", "other", ["validation", "validation.other"], 2864),
    "test-other": ("test-other", "other", ["test", "test.other"], 2939),
}


def safe_load_dataset(split_candidates, streaming=False, config="clean"):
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
                ds = load_dataset(d_name, config, split=split, streaming=streaming)
                return ds, split
            except Exception as e:
                last_err = e
                continue

    raise RuntimeError(
        f"Failed to load LibriSpeech config {config!r} with split candidates {split_candidates}. "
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


def local_samples(subset_dir):
    """Read the official OpenSLR speaker/chapter transcript and FLAC layout."""
    transcripts = sorted(subset_dir.glob("*/*/*.trans.txt"))
    if not transcripts:
        raise FileNotFoundError(f"No LibriSpeech chapter transcripts found under {subset_dir}")
    for transcript in transcripts:
        speaker, chapter = transcript.parent.parent.name, transcript.parent.name
        for line in transcript.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            sample_id, text = line.split(maxsplit=1)
            if not sample_id.startswith(f"{speaker}-{chapter}-") or not sample_id.split("-")[-1].isdigit():
                raise ValueError(f"Unexpected utterance ID {sample_id!r} in {transcript}")
            yield {"id": sample_id, "text": text, "speaker_id": speaker, "chapter_id": chapter,
                   "audio": {"path": transcript.parent / f"{sample_id}.flac"}}


def save_eval_audio(audio, destination):
    import io
    import soundfile as sf

    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".flac", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        if audio.get("bytes"):
            source = io.BytesIO(audio["bytes"])
        elif "array" in audio:
            sf.write(temp_path, audio["array"], audio["sampling_rate"], format="FLAC")
            source = None
        else:
            source = audio["path"]
        if source is not None:
            with sf.SoundFile(source) as stream:
                if stream.format == "FLAC":
                    if isinstance(source, io.BytesIO):
                        temp_path.write_bytes(audio["bytes"])
                    else:
                        shutil.copyfile(source, temp_path)
                else:
                    sf.write(temp_path, stream.read(dtype="int16"), stream.samplerate, format="FLAC")
        info = sf.info(temp_path)
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Expected nonempty mono 16 kHz audio for {destination.name}")
        temp_path.replace(destination)
        return info.frames / info.samplerate
    finally:
        temp_path.unlink(missing_ok=True)


def prepare_subset(split_candidates: list, local_name: str, manifest_filename: str,
                   config="clean", local_root=None):
    """Prepare an evaluation split from Hugging Face or extracted OpenSLR audio."""
    out_audio_dir = LIBRI_AUDIO_ROOT / local_name
    out_audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = DATA_DIR / manifest_filename
    print(f"\n---> Preparing {local_name}...")
    if local_root is None:
        dataset, split = safe_load_dataset(split_candidates, streaming=True, config=config)
        print(f"     Connected to config {config!r}, split {split!r}")
        samples = disable_audio_decoding(dataset)
    else:
        samples = local_samples(local_root / local_name)

    expected = next(count for name, _, _, count in EVAL_SUBSETS.values() if name == local_name)
    seen = set()
    total_duration = 0.0
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=DATA_DIR,
                                     suffix=".jsonl", delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open("w", encoding="utf-8") as out:
            for sample in tqdm(samples, total=expected, desc=local_name):
                sample_id = sample["id"]
                if sample_id in seen or Path(sample_id).name != sample_id or not sample["text"].strip():
                    raise ValueError(f"Invalid or duplicate utterance {sample_id!r} in {local_name}")
                seen.add(sample_id)
                file_path = out_audio_dir / f"{sample_id}.flac"
                duration = save_eval_audio(sample["audio"], file_path)
                total_duration += duration
                entry = {
                    "id": f"libri_{sample_id}",
                    "audio": file_path.relative_to(PROJECT_ROOT).as_posix(),
                    "text": sample["text"],
                    "duration": round(duration, 3),
                    "speaker_id": str(sample["speaker_id"]),
                    "chapter_id": str(sample["chapter_id"]),
                    "domain": "native_english",
                    "source": f"librispeech_{local_name}",
                }
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if len(seen) != expected:
            raise ValueError(f"Incomplete {local_name}: expected {expected}, read {len(seen)} recordings")
        pending.replace(manifest_path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{local_name} ready: {len(seen)} recordings ({total_duration / 3600:.2f} h) in {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="Download and prepare LibriSpeech subsets for Continual Learning.")
    parser.add_argument(
        "--subsets", 
        nargs="+", 
        default=["replay", "test", "val"], 
        choices=["replay", *EVAL_SUBSETS, "all"],
        help="Subsets to prepare (default: replay, test, val)"
    )
    parser.add_argument(
        "--librispeech-root", type=Path,
        help="Read evaluation splits from an extracted OpenSLR LibriSpeech directory "
             "containing dev-clean, dev-other, etc. Replay uses the original streaming sampler."
    )
    parser.add_argument(
        "--replay-samples", 
        type=int, 
        default=1000, 
        help="Number of samples to draw for replay buffer (default: 1000)"
    )
    args = parser.parse_args()

    chosen = set(args.subsets)
    if "all" in chosen:
        chosen = {"replay", *EVAL_SUBSETS}
    check_dependencies(need_datasets=args.librispeech_root is None or "replay" in chosen)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LIBRI_AUDIO_ROOT.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print(f"  LibriSpeech Automation Suite (Seed: {RANDOM_SEED})")
    print(f"  Target Subsets: {sorted(list(chosen))}")
    print("=================================================================")

    if "replay" in chosen:
        prepare_replay_buffer(num_samples=args.replay_samples)

    for key, (name, config, splits, _) in EVAL_SUBSETS.items():
        if key in chosen:
            prepare_subset(splits, name, f"manifest_librispeech_{name.replace('-', '_')}.jsonl",
                           config=config, local_root=args.librispeech_root)

    print("\n=================================================================")
    print("  All requested LibriSpeech subsets have been prepared successfully!")
    print(f"  Audio directory : {LIBRI_AUDIO_ROOT.relative_to(PROJECT_ROOT)}")
    print(f"  Manifests dir   : {DATA_DIR.relative_to(PROJECT_ROOT)}")
    print("=================================================================\n")


if __name__ == "__main__":
    main()
