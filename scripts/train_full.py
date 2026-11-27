#!/usr/bin/env python3
"""Full-parameter Whisper SFT with MPS/CUDA/CPU, durable resumption and shared evaluation."""
import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import torch
import transformers
from filelock import FileLock, Timeout
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_whisper import evaluate_dataset, load_audio, load_manifest, sha256, synchronize, write_json
from scripts.train_soft_prompt import prepare_validation_directory
from scripts.training_checkpoint import publish_full_checkpoint, resolve_checkpoint


def teacher_forcing_batch(model, tokenizer, texts, device):
    """Predict transcript and EOS; mask language/task controls and padded positions."""
    prefix = list(tokenizer.prefix_tokens)
    sequences = [prefix + tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
                 for text in texts]
    length = max(len(ids) - 1 for ids in sequences)
    if length > model.config.max_target_positions:
        raise ValueError('Transcript exceeds decoder context; refusing silent truncation')
    decoder = torch.full((len(texts), length), tokenizer.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(decoder)
    labels = torch.full_like(decoder, -100)
    for i, ids in enumerate(sequences):
        n = len(ids) - 1
        decoder[i, :n] = torch.tensor(ids[:-1], device=device)
        mask[i, :n] = 1
        labels[i, :n] = torch.tensor(ids[1:], device=device)
        labels[i, :len(prefix)-1] = -100
    return {'decoder_input_ids': decoder, 'decoder_attention_mask': mask, 'labels': labels}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'models/whisper-small')
    p.add_argument('--out-dir', type=Path, default=ROOT/'runs/full_sft_lr1e-5_mps')
    p.add_argument('--device', choices=['auto', 'mps', 'cuda', 'cpu'], default='auto')
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--grad-accum', type=int, default=16)
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup-steps', type=int, default=50)
    p.add_argument('--seed', type=int, default=18781)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--max-new-tokens', type=int, default=424, help='Same limit as the soft-prompt matched baseline')
    p.add_argument('--train-manifest', type=Path, default=ROOT/'data/manifest_train_dual.jsonl')
    p.add_argument('--max-train-samples', type=int, help='Smoke test only')
    p.add_argument('--max-val-samples', type=int, help='Smoke test only')
    p.add_argument('--resume-run', type=Path)
    p.add_argument('--skip-final-evaluation', action='store_true')
    a = p.parse_args()
    if a.resume_run:
        supplied = {v.split('=')[0] for v in sys.argv[1:] if v.startswith('--')}
        if supplied - {'--resume-run', '--model', '--device', '--save-every', '--skip-final-evaluation'}:
            p.error('--resume-run restores hyperparameters; only model/device/save-every/skip-final-evaluation may be overridden')
        a.out_dir = a.resume_run.resolve()
        saved = json.loads((a.out_dir/'config.json').read_text())
        a.train_manifest = Path(saved.get('train_manifest', a.train_manifest))
        for key in ['model', 'device', 'epochs', 'batch_size', 'grad_accum', 'eval_batch_size',
                    'lr', 'warmup_steps', 'seed', 'save_every', 'max_new_tokens', 'max_train_samples', 'max_val_samples']:
            if '--'+key.replace('_', '-') not in supplied:
                setattr(a, key, Path(saved[key]) if key == 'model' else saved[key])
    for key in ['epochs', 'batch_size', 'grad_accum', 'eval_batch_size', 'save_every', 'max_new_tokens']:
        if getattr(a, key) < 1:
            p.error(f'{key} must be positive')
    for key in ['max_train_samples', 'max_val_samples']:
        if getattr(a, key) is not None and getattr(a, key) < 1:
            p.error(f'{key} must be positive')
    if a.lr <= 0 or a.warmup_steps < 0 or a.max_new_tokens > 444:
        p.error('Invalid LR/warmup/decoder generation budget')
    if (a.max_train_samples or a.max_val_samples) and not a.skip_final_evaluation:
        p.error('Smoke subsets require --skip-final-evaluation')
    return a


def main():
    a = parse_args()
    if a.device == 'auto':
        a.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if a.device == 'mps' and not torch.backends.mps.is_available():
        raise SystemExit('MPS unavailable')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')
    torch.manual_seed(a.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    a.model = a.model.resolve()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Shared accelerator lock also prevents two full trainers in different directories.
    accelerator_lock = FileLock(ROOT/f'.{a.device}-training.lock')
    run_lock = FileLock(out/'.training.lock')
    try:
        accelerator_lock.acquire(timeout=0)
        run_lock.acquire(timeout=0)
    except Timeout:
        raise SystemExit('Another trainer owns this accelerator or output directory')
    if (out/'config.json').exists() and not a.resume_run:
        raise SystemExit('Existing run; use --resume-run or a new output directory')
    resumed = resolve_checkpoint(out/'last') if a.resume_run else None
    train_path = a.train_manifest.resolve()
    val_path = ROOT/'data/manifest_val_dual.jsonl'
    train = load_manifest(train_path, limit=a.max_train_samples)
    validation = load_manifest(val_path, limit=a.max_val_samples)
    base_files = sorted({*a.model.glob('*.json'), *a.model.glob('*.safetensors'), *a.model.glob('merges.txt')})
    config = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
                 if k not in {'resume_run', 'skip_final_evaluation'}},
              'method': 'full_sft', 'dtype': 'float32', 'weight_decay': 0,
              'gradient_checkpointing': True, 'use_reentrant': False,
              'effective_batch_size': a.batch_size*a.grad_accum,
              'training_utterances': len(train), 'validation_utterances': len(validation),
              'train_manifest_sha256': sha256(train_path), 'val_manifest_sha256': sha256(val_path),
              'base_model_sha256': {p.name: sha256(p) for p in base_files},
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'python': sys.version, 'machine': platform.platform(),
              'spec_augment': False, 'optimizer_foreach': False,
              'train_all_parameters': True, 'control_token_loss': False}
    if resumed:
        original = json.loads((out/'config.json').read_text())
        runtime = {'model', 'out_dir', 'device', 'save_every', 'torch', 'python', 'machine'}
        if {k: v for k, v in config.items() if k not in runtime} != {k: v for k, v in original.items() if k not in runtime}:
            raise SystemExit('Training config/data/base changed; use a new run directory')
        config = original
    else:
        write_json(out/'config.json', config)
    processor = WhisperProcessor.from_pretrained(a.model, local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language='en', task='transcribe', predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(resumed or a.model, local_files_only=True,
                                                           dtype=torch.float32, attn_implementation='sdpa')
    model.requires_grad_(True)
    model.config.apply_spec_augment = False
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.to(a.device).train()
    parameters = list(model.parameters())
    assert all(p.requires_grad for p in parameters)
    optimizer = torch.optim.AdamW(parameters, lr=a.lr, weight_decay=0, foreach=False)
    groups_per_epoch = math.ceil(len(train)/config['effective_batch_size'])
    total_steps = a.epochs*groups_per_epoch
    def lr_scale(step):
        if a.warmup_steps and step < a.warmup_steps:
            return (step+1)/a.warmup_steps
        progress = (step-a.warmup_steps)/max(1, total_steps-a.warmup_steps)
        return 0.1+0.9*0.5*(1+math.cos(math.pi*min(1, max(0, progress))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    state = {'epoch': 0, 'next_group': 0, 'global_step': 0, 'best_val_wer': float('inf'),
             'best_epoch': None, 'training_seconds': 0., 'validation_seconds': 0.,
             'checkpoint_seconds': 0., 'max_observed_mps_allocated_bytes': 0,
             'started_at_utc': datetime.now(timezone.utc).isoformat()}
    if resumed:
        saved = torch.load(resumed/'training_state.pt', map_location='cpu', weights_only=True)
        state = saved['state']
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['cpu_rng_state'])
        if a.device == 'mps' and 'mps_rng_state' in saved:
            torch.mps.set_rng_state(saved['mps_rng_state'])
        if a.device == 'cuda' and 'cuda_rng_state' in saved:
            torch.cuda.set_rng_state(saved['cuda_rng_state'])
        del saved
        gc.collect()
    def checkpoint(folder, training=True):
        started = time.perf_counter()
        payload = None
        if training:
            payload = {'state': dict(state), 'optimizer': optimizer.state_dict(),
                       'scheduler': scheduler.state_dict(), 'cpu_rng_state': torch.get_rng_state()}
            if a.device == 'mps':
                payload['mps_rng_state'] = torch.mps.get_rng_state()
            if a.device == 'cuda':
                payload['cuda_rng_state'] = torch.cuda.get_rng_state()
        result = publish_full_checkpoint(model, folder, {**config, 'global_step': state['global_step'],
                                         'best_epoch': state['best_epoch'], 'best_val_wer': state['best_val_wer']}, payload)
        state['checkpoint_seconds'] += time.perf_counter()-started
        return result
    print(f'Full SFT: {sum(p.numel() for p in parameters):,} trainable parameters; {len(train)} train / {len(validation)} validation', flush=True)
    print(f'{total_steps} optimizer updates; device={a.device}, microbatch={a.batch_size}, effective batch={config["effective_batch_size"]}, FP32; gradient checkpointing on', flush=True)
    with (out/'sessions.jsonl').open('a') as handle:
        handle.write(json.dumps({'started_at_utc': datetime.now(timezone.utc).isoformat(), 'device': a.device,
                                 'resumed_step': state['global_step'], 'save_every': a.save_every,
                                 'machine': platform.platform(), 'torch': torch.__version__})+'\n')
    if not resumed:
        checkpoint(out/'last')
    stop_requested = False
    validating = False
    def request_stop(signum, frame):
        nonlocal stop_requested
        if validating:
            raise KeyboardInterrupt
        stop_requested = True
        print('Stop requested: finish optimizer update, then publish durable checkpoint.', flush=True)
    handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    normalizer = EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    with (out/'log.jsonl').open('a', buffering=1) as log:
        while state['epoch'] < a.epochs:
            epoch = state['epoch']
            order = torch.randperm(len(train), generator=torch.Generator().manual_seed(a.seed+epoch)).tolist()
            model.train()
            if a.device == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            for group in range(state['next_group'], groups_per_epoch):
                synchronize(torch, a.device)
                started = time.perf_counter()
                rows = [train[i] for i in order[group*config['effective_batch_size']:(group+1)*config['effective_batch_size']]]
                teacher = teacher_forcing_batch(model, processor.tokenizer, [r['text'] for r in rows], a.device)
                tokens = int((teacher['labels'] != -100).sum())
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0.
                for begin in range(0, len(rows), a.batch_size):
                    subset = rows[begin:begin+a.batch_size]
                    audios = []
                    for r in subset:
                        audio, duration = load_audio(ROOT/r['audio'])
                        if duration > 30:
                            raise ValueError('Training audio exceeds 30 seconds; explicit chunking required')
                        audios.append(audio)
                    features = processor.feature_extractor(audios, sampling_rate=16000, return_tensors='pt').input_features.to(a.device)
                    target = {k: v[begin:begin+len(subset)] for k, v in teacher.items()}
                    n = int((target['labels'] != -100).sum())
                    loss = model(input_features=features, **target, use_cache=False).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Non-finite loss at step {state["global_step"]}')
                    (loss*(n/tokens)).backward()
                    loss_sum += float(loss.detach())*n
                    if a.device == 'mps':
                        state['max_observed_mps_allocated_bytes'] = max(state['max_observed_mps_allocated_bytes'], torch.mps.current_allocated_memory())
                    del features, loss, target
                norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1., foreach=False))
                if not math.isfinite(norm):
                    raise RuntimeError('Non-finite gradient; last durable checkpoint is preserved')
                optimizer.step()
                scheduler.step()
                if a.device == 'mps':
                    state['max_observed_mps_allocated_bytes'] = max(state['max_observed_mps_allocated_bytes'], torch.mps.current_allocated_memory())
                optimizer.zero_grad(set_to_none=True)
                del teacher
                synchronize(torch, a.device)
                elapsed = time.perf_counter()-started
                state['global_step'] += 1
                state['next_group'] = group+1
                state['training_seconds'] += elapsed
                record = {'event': 'train', 'epoch': epoch+1, 'step': state['global_step'], 'loss': loss_sum/tokens,
                          'lr': scheduler.get_last_lr()[0], 'gradient_norm': norm, 'seconds': elapsed,
                          'training_seconds': state['training_seconds'], 'examples': len(rows),
                          'mps_observed_allocated_bytes': state['max_observed_mps_allocated_bytes']}
                log.write(json.dumps(record)+'\n')
                print(f'epoch={epoch+1} step={state["global_step"]}/{total_steps} loss={record["loss"]:.4f} lr={record["lr"]:.6g} seconds/update={elapsed:.2f}', flush=True)
                if state['global_step'] % a.save_every == 0 or stop_requested:
                    checkpoint(out/'last')
                if stop_requested:
                    print(f'Saved step {state["global_step"]}; resume with --resume-run {out}', flush=True)
                    return
            if a.device == 'cuda':
                state['peak_train_cuda_bytes'] = max(state.get('peak_train_cuda_bytes', 0), torch.cuda.max_memory_allocated())
            epoch_snapshot = checkpoint(out/'last')
            val_out = out/f'validation_epoch_{epoch+1}'
            protocol = {'model_sha256': sha256(epoch_snapshot/'model.safetensors'),
                        'manifest_sha256': sha256(val_path), 'selected_utterances': len(validation),
                        'device': a.device, 'dtype': 'float32', 'batch_size': a.eval_batch_size,
                        'normalizer': 'english', 'num_beams': 1, 'max_new_tokens': a.max_new_tokens,
                        'transformers': transformers.__version__}
            resume_validation = prepare_validation_directory(val_out, protocol)
            val_args = argparse.Namespace(resume=resume_validation, batch_size=a.eval_batch_size, device=a.device,
                                          num_beams=1, max_new_tokens=a.max_new_tokens)
            model.eval()
            started = time.perf_counter()
            validating = True
            try:
                metrics = evaluate_dataset('l2_val_dual', validation, val_out, model, processor, normalizer, torch, val_args, torch.float32)
            except KeyboardInterrupt:
                print(f'Validation interrupted; resume with --resume-run {out}', flush=True)
                return
            finally:
                validating = False
            state['validation_seconds'] += time.perf_counter()-started
            value = metrics['wer_percent']
            log.write(json.dumps({'event': 'validation', 'epoch': epoch+1, 'step': state['global_step'], 'wer_percent': value})+'\n')
            state['epoch'] = epoch+1
            state['next_group'] = 0
            if value < state['best_val_wer']:
                state['best_val_wer'] = value
                state['best_epoch'] = epoch+1
                checkpoint(out/'best', training=False)
            checkpoint(out/'last')
    for sig, handler in handlers.items():
        signal.signal(sig, handler)
    best = resolve_checkpoint(out/'best', training=False)
    summary = {**state, 'status': 'trained', 'trainable_parameters': sum(p.numel() for p in parameters),
               'checkpoint_bytes': (best/'model.safetensors').stat().st_size, 'config': config,
               'finished_training_at_utc': datetime.now(timezone.utc).isoformat()}
    write_json(out/'train_summary.json', summary)
    del model, parameters, optimizer, scheduler
    gc.collect()
    if a.device == 'mps':
        torch.mps.empty_cache()
    if a.device == 'cuda':
        torch.cuda.empty_cache()
    if not a.skip_final_evaluation:
        baseline = ROOT/f'results/baseline_whisper-small_{a.device}_fp32_tokens{a.max_new_tokens}'
        results = ROOT/'results'/out.name
        common = [sys.executable, str(ROOT/'scripts/eval_whisper.py'), '--model', str(a.model), '--offline',
                  '--device', a.device, '--dtype', 'float32', '--batch-size', str(a.eval_batch_size),
                  '--max-new-tokens', str(a.max_new_tokens), '--sets', 'l2_test', 'ls_test']
        for directory, extra in [(baseline, ['--run-name', f'Whisper-small matched baseline ({a.max_new_tokens} tokens)']),
                                 (results, ['--run-name', out.name, '--full-checkpoint', str(out/'best'),
                                            '--baseline-summary', str(baseline/'summary.json')])]:
            command = common+['--output-dir', str(directory)]+extra
            if (directory/'run_config.json').exists():
                command += ['--resume']
            subprocess.run(command, cwd=ROOT, check=True)
        summary.update(status='complete', evaluation_summary=str(results/'summary.json'),
                       finished_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(out/'train_summary.json', summary)
    print('Training summary:', out/'train_summary.json', flush=True)


if __name__ == '__main__':
    main()
