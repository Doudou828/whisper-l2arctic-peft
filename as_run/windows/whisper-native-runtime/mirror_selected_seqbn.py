"""Verify and publish one native Windows SeqBn continuation in the original WSL workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import uuid
import zipfile


RUN = Path("runs/sequential_encoder_adapter_18781")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_head_from_local_tensor(source, existing, temp):
    # PyTorch may change the archive's serialization ID across hosts even when the
    # frozen projection weights are identical. Preserve the source archive bytes.
    def tensor_span(path):
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("pytorch_model_head/data/0")
        assert info.compress_type == zipfile.ZIP_STORED
        with path.open("rb") as f:
            f.seek(info.header_offset)
            header = f.read(30)
        assert header[:4] == b"PK\x03\x04"
        namesize, extrasize = struct.unpack("<HH", header[26:30])
        return info.header_offset + 30 + namesize + extrasize, info.file_size, info.CRC
    src_start, size, crc = tensor_span(source)
    old_start, old_size, old_crc = tensor_span(existing)
    if size != old_size or crc != old_crc:
        shutil.copyfile(source, temp)
        return
    with source.open("rb") as src, existing.open("rb") as local, temp.open("wb") as dst:
        dst.write(src.read(src_start))
        local.seek(old_start)
        left = size
        while left:
            buf = local.read(min(4 * 1024**2, left))
            if not buf:
                raise EOFError(existing)
            dst.write(buf)
            left -= len(buf)
        src.seek(src_start + size)
        shutil.copyfileobj(src, dst)


def publish(source, destination, digest, duplicate=None, local_head=None):
    if destination.is_file():
        if sha(destination) != digest:
            raise ValueError(f"An existing file differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        if duplicate:
            os.link(duplicate, temp)
        elif local_head is not None:
            copy_head_from_local_tensor(source, local_head, temp)
        else:
            shutil.copyfile(source, temp)
        if sha(temp) != digest:
            raise ValueError(f"SHA256 mismatch: {source}")
        # Publish exclusively. Readers see only the already-verified complete bytes.
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def mirror(native, wsl, stage):
    assert os.name == "posix" and wsl.name == "whisper_joint_pilot"
    prefix = RUN / f"stage{stage}"
    receipt = prefix / "deployment.json"
    data = json.loads((native / receipt).read_bytes())
    assert data["stage"] == stage and data["kind"] == "adapter"
    selected = Path(data["checkpoint"])
    assert selected.is_relative_to(RUN) and ".." not in selected.parts
    previous = json.loads((wsl / RUN / f"stage{stage-1}/deployment.json").read_bytes())
    assert previous["checkpoint"] == data["incoming_checkpoint"]
    assert data["initial_encoder_sha256"] == previous["deployed_encoder_sha256"]
    assert data["initial_frozen_decoder_sha256"] == previous["deployed_frozen_decoder_sha256"]
    for rel in (RUN / "windows_continuation_protocol.json", Path("scripts/train_sequential_encoder_adapter_windows.py")):
        publish(native / rel, wsl / rel, sha(native / rel))
    mode = native / prefix / "activation_checkpointing.json"
    if mode.is_file():
        publish(mode, wsl / prefix / mode.name, sha(mode))
        for name in ("checkpointed_seqbn_stage3.py", "guard_checkpointed_seqbn.py", "seqbn-stage3-checkpoint-control.log"):
            src = native.parent / name
            publish(src, wsl / prefix / "execution" / name, sha(src))
    for name, digest in data["selected_checkpoint_hashes"].items():
        assert Path(name).name == name
        old = wsl / previous["checkpoint"] / name
        duplicate = old if previous["selected_checkpoint_hashes"].get(name) == digest else None
        local_head = old if name == "pytorch_model_head.bin" and old.is_file() else None
        publish(native / selected / name, wsl / selected / name, digest, duplicate, local_head)
    publish(native / receipt, wsl / receipt, sha(native / receipt))
    print(f"Verified WSL stage {stage}: {selected} at update {data['best_step']}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--native", required=True, type=Path)
    ap.add_argument("--wsl", required=True, type=Path)
    ap.add_argument("--stage", required=True, type=int, choices=(2, 3))
    args = ap.parse_args()
    import fcntl
    folder = args.wsl / RUN / f"stage{args.stage}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".native-mirror.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        mirror(args.native, args.wsl, args.stage)
