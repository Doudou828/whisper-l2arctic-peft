"""Durable, versioned checkpoints with an atomic pointer and checksum fallback."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import shutil
import time

import torch

from scripts.soft_prompt import save_soft_prompt


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _sync(path):
    if os.name == 'nt' and Path(path).is_dir():
        return
    # The Windows CRT flushes a file through FlushFileBuffers, which requires write access.
    descriptor = os.open(path, os.O_RDWR if os.name == 'nt' else os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _seal(folder):
    files = [p for p in folder.iterdir() if p.is_file() and p.name != 'checkpoint.json']
    (folder/'checkpoint.json').write_text(json.dumps({p.name: _hash(p) for p in files}, indent=2)+'\n')
    for path in folder.iterdir():
        if path.is_file():
            _sync(path)
    _sync(folder)


def _valid(folder, training):
    try:
        full = (folder/'full_tuning_config.json').exists()
        config = json.loads((folder/('full_tuning_config.json' if full else 'soft_prompt_config.json')).read_text())
        required = ({'full_tuning_config.json', 'model.safetensors', 'config.json'} if full
                    else {'soft_prompt_config.json', 'soft_prompt.safetensors'})
        if training:
            required.add('training_state.pt')
        if (folder/'checkpoint.json').exists():
            hashes = json.loads((folder/'checkpoint.json').read_text())
            if not required.issubset(hashes):
                return False
            return all((folder/name).is_file() and _hash(folder/name) == value for name, value in hashes.items())
        # Compatibility with checkpoints saved before atomic snapshots existed.
        if not all((folder/name).is_file() for name in required):
            return False
        if training:
            state = torch.load(folder/'training_state.pt', map_location='cpu', weights_only=True)
            return state['state']['global_step'] == config['global_step']
        return True
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError):
        return False


def resolve_checkpoint(folder, training=True):
    """Return the published snapshot, or the newest complete backup if damaged."""
    folder = Path(folder)
    pointer = folder/'current.json'
    if pointer.exists():
        try:
            relative = json.loads(pointer.read_text())['snapshot']
            candidate = (folder/relative).resolve()
            if _valid(candidate, training):
                return candidate
        except (OSError, ValueError, KeyError):
            pass
    elif _valid(folder, training):
        return folder.resolve()
    store = folder.parent/'checkpoints'/folder.name
    for candidate in sorted(store.glob('step-*'), reverse=True):
        if _valid(candidate, training):
            print(f'Recovering {folder.name} from complete backup: {candidate}', flush=True)
            return candidate.resolve()
    raise ValueError(f'No complete checkpoint available in {folder} or {store}')


def publish_checkpoint(model, folder, prompt_config, training_state=None):
    """Write/fsync all files before publishing; retain two complete generations."""
    return _publish(folder, prompt_config['global_step'],
                    lambda staging: save_soft_prompt(model, staging, prompt_config), training_state)


def publish_full_checkpoint(model, folder, config, training_state=None):
    """Save complete HF weights with the same durable pointer/recovery protocol."""
    def save(staging):
        model.save_pretrained(staging, safe_serialization=True)
        (staging/'full_tuning_config.json').write_text(json.dumps(config, indent=2)+'\n')
    return _publish(folder, config['global_step'], save, training_state)


def _publish(folder, step, save, training_state):
    folder = Path(folder)
    store = folder.parent/'checkpoints'/folder.name
    store.mkdir(parents=True, exist_ok=True)
    name = f"step-{step:012d}-{time.time_ns()}"
    staging = store/('.'+name+'.tmp')
    staging.mkdir()
    save(staging)
    if training_state is not None:
        torch.save(training_state, staging/'training_state.pt')
    _seal(staging)
    snapshot = store/name
    staging.replace(snapshot)
    _sync(store)
    folder.mkdir(parents=True, exist_ok=True)
    pointer = folder/'current.json.tmp'
    pointer.write_text(json.dumps({'snapshot': os.path.relpath(snapshot, folder)})+'\n')
    _sync(pointer)
    pointer.replace(folder/'current.json')
    _sync(folder)
    _sync(folder.parent)
    # Keep the previous complete snapshot for checksum-based fallback.
    backups = sorted((p for p in store.glob('step-*') if p != snapshot), reverse=True)
    for old in backups[1:]:
        shutil.rmtree(old)
    return snapshot
