"""Preserve durable atomic checkpoint publication using a writable Windows CRT handle."""
import os
from pathlib import Path

def install():
    if os.name!="nt":return
    from scripts import training_checkpoint
    def windows_sync(path):
        path=Path(path)
        if path.is_dir():return
        # Windows _commit/FlushFileBuffers requires a writable file handle.
        with path.open("r+b",buffering=0) as stream:
            os.fsync(stream.fileno())
    training_checkpoint._sync=windows_sync
