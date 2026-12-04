"""Resolve a Hugging Face Whisper checkpoint and enumerate its effective model files."""
import json
from pathlib import Path

PROCESSOR_PATTERNS = ["*.json", "merges.txt", "*.model", "*.jinja", "chat_templates/*.jinja"]
SAFE = "model.safetensors"
BIN = "pytorch_model.bin"


def model_files(path):
    path = Path(path)
    if not (path / "config.json").is_file():
        raise ValueError(f"Missing model configuration in {path}")
    # Hugging Face prefers safetensors over native PyTorch weights.
    weights = []
    for name in (SAFE, BIN):
        single = path / name
        if single.is_file():
            weights = [single]
            break
        index = path / (name + ".index.json")
        if index.is_file():
            mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"Invalid sharded weight map in {index}")
            shards = []
            for filename in set(mapping.values()):
                if not isinstance(filename, str) or Path(filename).name != filename:
                    raise ValueError(f"Invalid shard name in {index}")
                shard = path / filename
                if not shard.is_file():
                    raise ValueError(f"Missing indexed model shard {shard}")
                shards.append(shard)
            weights = [index, *shards]
            break
    if not weights:
        raise ValueError(f"Missing Hugging Face weights ({SAFE} or {BIN}, including their sharded forms) in {path}")
    processor_files = {p for pat in PROCESSOR_PATTERNS for p in path.glob(pat)
                       if p.is_file() and not p.name.endswith(".index.json")}
    return sorted(processor_files.union(weights))


def resolve_model(source, offline=False):
    source = str(source)
    path = Path(source).expanduser()
    if path.is_dir():
        model_files(path)
        return path.resolve()
    if path.is_absolute() or source.startswith((".", "~")):
        raise ValueError(f"Local model directory does not exist: {path}")
    from huggingface_hub import snapshot_download

    # Use a complete cached revision when available. Resolve once so all child jobs use
    # exactly the same snapshot, even if the remote's default revision changes.
    try:
        cached = Path(snapshot_download(source, local_files_only=True))
        model_files(cached)
    except (OSError, ValueError):
        if offline:
            raise ValueError(f"No complete cached Hugging Face snapshot for {source}") from None
    else:
        return cached.resolve()

    safe_patterns = [*PROCESSOR_PATTERNS, SAFE, "model-*-of-*.safetensors"]
    path = Path(snapshot_download(source, allow_patterns=safe_patterns))
    if not (path / SAFE).is_file() and not (path / (SAFE + ".index.json")).is_file():
        # snapshot_download returns the immutable commit directory. Fetch bins only
        # for revisions without safetensors to avoid downloading duplicate formats.
        path = Path(snapshot_download(source, revision=path.name,
                                      allow_patterns=[*PROCESSOR_PATTERNS, BIN, "pytorch_model-*-of-*.bin"]))
    model_files(path)
    return path.resolve()
