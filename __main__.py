"""Extract the runnable ZIP into a project directory and launch the seed-18781 pilot."""
import hashlib
import os
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def stage(archive, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                raise ValueError(f"Invalid package member: {entry.filename}")
            if entry.is_dir():
                continue
            dest = directory.joinpath(*path.parts)
            if not dest.resolve().is_relative_to(directory.resolve()):
                raise ValueError(f"Package path leaves project: {dest}")
            content = source.read(entry)
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).digest() != hashlib.sha256(content).digest():
                    raise SystemExit(f"Existing file differs from package: {dest}. Preserve or move your copy before retrying.")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
                handle.write(content)
                temporary = Path(handle.name)
            try:
                os.link(temporary, dest)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.platform != "linux":
        raise SystemExit("Launch this ZIP with python3 on Linux or inside WSL.")
    root = Path(os.environ.get("WHISPER_PROJECT_ROOT", Path.cwd() / "whisper_joint_pilot")).expanduser().resolve()
    stage(Path(sys.argv[0]), root)
    print(f"Launching in {root}", flush=True)
    os.chdir(root)
    os.execvp("bash", ["bash", str(root / "run_ubuntu_recovered.sh"), *sys.argv[1:]])
