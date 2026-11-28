"""Verify the frozen comparison inputs and install its small protocol files."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ROOT / "protocols/sequential_18781"
RANKING = ROOT / "runs/sequential-method-ranking-18781"
FULL_PROMPT = ROOT / "runs/sequential_sft_prompt_18781"
ENCODER = ROOT / "runs/sequential_encoder_adapter_18781"
POOLED = ROOT / "runs/data_efficiency_18781"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Frozen SHA-256 mismatch at {path}: {actual} != {expected}")


def install(content, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if content != destination.read_bytes():
            raise ValueError(f"Existing protocol differs at {destination}")
    else:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            stream.write(content)
        try:
            Path(stream.name).replace(destination)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def verify_librispeech():
    import soundfile as sf

    sources = read(PROTOCOLS / "librispeech.json")
    seen = set()
    for source in sources["splits"]:
        config, partition, _ = source["source_file"].split("/")
        split = ("dev" if partition == "validation" else "test") + "_" + config
        manifest = ROOT / "data" / f"manifest_librispeech_{split}.jsonl"
        verify(manifest, source["manifest_sha256"])
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        files, pcm = hashlib.sha256(), hashlib.sha256()
        frames = 0
        for row in sorted(rows, key=lambda item: item["id"]):
            key = row["id"]
            if key in seen:
                raise ValueError(f"Repeated LibriSpeech ID {key}")
            seen.add(key)
            path = ROOT / row["audio"]
            prefix = key.encode() + b"\0"
            files.update(prefix + bytes.fromhex(sha(path)))
            with sf.SoundFile(path) as audio:
                if (audio.samplerate, audio.channels, audio.subtype, audio.format) != (16000, 1, "PCM_16", "FLAC"):
                    raise ValueError(f"Unexpected audio format at {path}")
                samples = audio.read(dtype="int16").astype("<i2", copy=False)
                frames += len(samples)
            pcm.update(prefix + hashlib.sha256(samples.tobytes()).digest())
        expected = (source["sorted_id_nul_flac_sha256"], source["sorted_id_nul_pcm_sha256"],
                    source["pcm_frames"], source["recordings"])
        if (files.hexdigest(), pcm.hexdigest(), frames, len(rows)) != expected:
            raise ValueError(f"LibriSpeech corpus fingerprint mismatch for {split}")
    if len(seen) != sources["recordings"]:
        raise ValueError("Combined LibriSpeech coverage mismatch")
    print(f"Verified FLAC and decoded PCM fingerprints for all {len(seen)} source recordings.")


def prepare(check_only=False, regenerated_pooled=False):
    comparison = read(PROTOCOLS / "comparison.json")
    spec = read(PROTOCOLS / "full_and_prompt.json")
    # The publication incorporates the verified Windows file-handle fix in the
    # shared checkpoint writer. Keep the as-run input protocol unchanged on disk.
    spec["code_sha256"]["training_checkpoint.py"] = "6db0aa527764cf2a4f42e2a00ef785f15fe0a2f66b01e1167ac2f8b6c00ed4fe"
    adapter = read(PROTOCOLS / "encoder_adapter.json")
    base = ROOT / "models/whisper-small"
    verify(base / "model.safetensors", spec["base_weights_sha256"])
    for name, expected in read(POOLED / "fit_sft_100/config.json")["base_model_sha256"].items():
        verify(base / name, expected)
    for name, expected in spec["code_sha256"].items():
        verify(ROOT / "scripts" / name, expected)
    for name, expected in spec["manifests_sha256"].items():
        verify(ROOT / "data/followup_18781" / name, expected)
    for name, expected in spec["order_sha256"].items():
        verify(FULL_PROMPT / name, expected)
    for name, key in (("train_adapter.py", "native_trainer_sha256"),
                      ("adapter_model.py", "native_model_sha256"),
                      ("train_sequential_encoder_adapter.py", "implementation_sha256")):
        verify(ROOT / "scripts" / name, adapter[key])
    verify(ROOT / "scripts/eval_whisper.py", comparison["evaluator_sha256"])
    verify(ROOT / "data/followup_18781/protocol.json", comparison["splits_sha256"])
    pooled = POOLED / "data_efficiency_results.json"
    comparison_content = (PROTOCOLS / "comparison.json").read_bytes()
    if regenerated_pooled:
        if read(pooled)["status"] != "complete":
            raise ValueError("The regenerated pooled comparison is incomplete")
        comparison["pooled_results_sha256"] = sha(pooled)
        comparison["pooled_source"] = "local reproduction of the complete pooled recipes"
        comparison_content = (json.dumps(comparison, indent=2) + "\n").encode()
    else:
        verify(pooled, comparison["pooled_results_sha256"])
    if not check_only:
        install(comparison_content, RANKING / "frozen_protocol.json")
        install((json.dumps(spec, indent=2) + "\n").encode(), FULL_PROMPT / "protocol.json")
        for name, destination in (
            ("unadapted.json", FULL_PROMPT / "stage0.json"),
            ("encoder_adapter.json", ENCODER / "frozen_protocol.json"),
            ("encoder_adapter_continuation.json", ENCODER / "windows_continuation_protocol.json"),
        ):
            install((PROTOCOLS / name).read_bytes(), destination)
        install((FULL_PROMPT / "expected_order_sha256.json").read_bytes(), ENCODER / "expected_lora_order_sha256.json")
    print("Verified the pinned backbone, recipes, nine manifests, training orders and pooled source.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--regenerated-pooled", action="store_true",
                        help="Pin a locally reproduced complete pooled grid for a new comparison.")
    parser.add_argument("--verify-librispeech", action="store_true",
                        help="Verify each original FLAC, decoded PCM and manifest fingerprint.")
    args = parser.parse_args()
    if args.verify_librispeech:
        verify_librispeech()
    prepare(args.check_only, args.regenerated_pooled)
