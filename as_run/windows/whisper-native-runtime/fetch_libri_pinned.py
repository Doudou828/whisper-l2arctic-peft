from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
CACHE = Path(__file__).resolve().parent / "netcache" / "official-openslr-12"


def download(entry):
    url = f"https://huggingface.co/datasets/openslr/librispeech_asr/resolve/{REVISION}/{entry['path']}"
    config, part, _ = entry["path"].split("/")
    name = ("dev" if part == "validation" else "test") + "-" + config
    target = CACHE / f"{name}.parquet"
    partial = target.with_suffix(".parquet.partial")
    expected = entry["lfs"]["oid"]
    if not target.exists():
        print("Downloading", name, flush=True)
        subprocess.run(["curl.exe", "-fsSL", "--retry", "3", "--connect-timeout", "15",
                        "--speed-time", "40", "--speed-limit", "5000", "--continue-at", "-",
                        "-o", str(partial), url], check=True)
        with partial.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Digest mismatch: " + name)
        partial.replace(target)
    print("Downloaded", name, flush=True)


if __name__ == "__main__":
    entries = json.loads((CACHE / "pinned-parquet-metadata.json").read_text())
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, entries))
