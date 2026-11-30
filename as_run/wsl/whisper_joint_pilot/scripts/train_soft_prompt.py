#!/usr/bin/env python3
"""Train shallow Whisper decoder-input soft prompts, then run matched two-domain evaluation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
import transformers
from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_whisper import evaluate_dataset, load_audio, load_manifest, sha256, synchronize, write_json
from scripts.soft_prompt import attach_soft_prompt, load_soft_prompt, prompt_parameter, teacher_forcing_batch
from scripts.training_checkpoint import publish_checkpoint, resolve_checkpoint


def frozen_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def prepare_validation_directory(folder, protocol):
    """Reuse cached predictions only for the identical prompt and evaluation inputs."""
    path=folder/'validation_config.json'
    if folder.exists() and any(folder.iterdir()):
        previous=json.loads(path.read_text()) if path.exists() else None
        if previous!=protocol:
            backup=folder.with_name(folder.name+f'_previous_{time.time_ns()}')
            folder.replace(backup)
            print(f'Validation inputs changed; preserving previous cache in {backup}',flush=True)
    folder.mkdir(parents=True,exist_ok=True)
    write_json(path,protocol)
    return (folder/'l2_val_dual.predictions.jsonl').exists()


def update_experiment_table():
    """Keep the English experiment log in sync with saved formal soft-prompt runs."""
    lines=['## Soft prompt run comparison (automatically updated)', '',
           'All runs select checkpoints by validation WER. Test results are descriptive;',
           'hyperparameter runs are selected by validation WER, not by test performance.',
           'These are single-seed experiments. Gains and forgetting are percentage points.', '',
           '| Run | LR | Status | Best epoch | Val WER (%) | L2 test WER (%) | LS test WER (%) | Target gain (pp) | Forgetting (pp) | Training hours |',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for path in sorted((ROOT/'runs').glob('*/config.json')):
        if path.parent.name.startswith('smoke_'):
            continue
        config=json.loads(path.read_text())
        if config.get('method')!='decoder_input_soft_prompt':
            continue
        summary_path=path.parent/'train_summary.json'
        training=json.loads(summary_path.read_text()) if summary_path.exists() else {}
        evaluation_path=Path(training.get('evaluation_summary',ROOT/'results'/path.parent.name/'summary.json'))
        evaluation=json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
        done=evaluation.get('status')=='complete'
        datasets=evaluation.get('datasets',{}) if done else {}
        comparison=evaluation.get('comparison',{}) if done else {}
        def value(v):
            return 'pending' if v is None else f'{v:.3f}'
        lines.append(f"| {path.parent.name} | {config['lr']:g} | {training.get('status','running')} "
                     f"| {training.get('best_epoch','pending')} | {value(training.get('best_val_wer'))} "
                     f"| {value(datasets.get('l2_test_dual',{}).get('wer_percent'))} "
                     f"| {value(datasets.get('libri_test_clean',{}).get('wer_percent'))} "
                     f"| {value(comparison.get('l2_test_dual',{}).get('target_gain_pp'))} "
                     f"| {value(comparison.get('libri_test_clean',{}).get('source_forgetting_pp'))} "
                     f"| {value(training['training_seconds']/3600 if 'training_seconds' in training else None)} |")
    begin='<!-- soft-prompt-results:start -->'; end='<!-- soft-prompt-results:end -->'
    block=begin+'\n'+'\n'.join(lines)+'\n'+end
    with FileLock(ROOT/'.experiment-log.lock'):
        path=ROOT/'EXPERIMENTS.md'
        existing=path.read_text() if path.exists() else '# Experiment log\n'
        if begin in existing and end in existing:
            existing=existing[:existing.index(begin)]+block+existing[existing.index(end)+len(end):]
        else:
            existing=existing.rstrip()+'\n\n'+block+'\n'
        temporary=path.with_suffix('.md.tmp')
        temporary.write_text(existing)
        temporary.replace(path)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=ROOT/'models/whisper-small')
    p.add_argument('--out-dir', type=Path, default=ROOT/'runs/soft_prompt_decoder_p20_lr1e-3_mps')
    p.add_argument('--device', choices=['auto','mps','cuda','cpu'], default='auto',
                   help='auto: CUDA, then MPS, then CPU; may be changed on resumption')
    p.add_argument('--num-tokens', type=int, default=20)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=4)
    p.add_argument('--eval-batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--warmup-steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=18781)
    p.add_argument('--save-every', type=int, default=10, help='Checkpoint every N optimizer updates')
    p.add_argument('--train-manifest', type=Path, default=ROOT/'data/manifest_train_dual.jsonl')
    p.add_argument('--max-train-samples', type=int, help='Smoke test only; formal run uses all training examples')
    p.add_argument('--max-val-samples', type=int, help='Smoke test only; formal run uses the full validation set')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--resume-run', type=Path, help='Resume a run using its saved hyperparameters; optional --device/--save-every overrides')
    p.add_argument('--skip-final-evaluation', action='store_true')
    args = p.parse_args()
    if args.resume_run:
        supplied = {item.split('=')[0] for item in sys.argv[1:] if item.startswith('--')}
        allowed = {'--resume-run', '--device', '--model', '--save-every', '--skip-final-evaluation'}
        if supplied - allowed:
            p.error('--resume-run restores saved hyperparameters; only --device, --model, --save-every and --skip-final-evaluation may be added')
        run = args.resume_run.resolve()
        saved = json.loads((run/'config.json').read_text())
        args.train_manifest = Path(saved.get('train_manifest', args.train_manifest))
        for name in ['model','num_tokens','epochs','batch_size','grad_accum','eval_batch_size',
                     'lr','warmup_steps','seed','max_train_samples','max_val_samples']:
            if name == 'model' and '--model' in supplied:
                continue
            setattr(args, name, Path(saved[name]) if name == 'model' else saved[name])
        if '--device' not in supplied:
            args.device = saved['device']
        args.out_dir = run
        args.resume = True
    for name in ['num_tokens','epochs','batch_size','grad_accum','eval_batch_size','save_every']:
        if getattr(args,name)<1: p.error(f'{name} must be positive')
    if args.lr<=0 or args.warmup_steps<0: p.error('Invalid learning rate or warmup')
    for name in ['max_train_samples','max_val_samples']:
        if getattr(args,name) is not None and getattr(args,name)<1: p.error(f'{name} must be positive')
    if not args.skip_final_evaluation and (args.max_train_samples or args.max_val_samples):
        p.error('Smoke-test subsets require --skip-final-evaluation')
    return args


def main():
    args=parse_args()
    if args.device=='auto':
        args.device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if args.device=='mps' and not torch.backends.mps.is_available(): raise SystemExit('MPS unavailable')
    if args.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    args.model=args.model.resolve(); out=args.out_dir.resolve()
    out.mkdir(parents=True,exist_ok=True)
    accelerator_lock=FileLock(ROOT/f'.{args.device}-training.lock')
    lock=FileLock(out/'.training.lock')
    try:
        accelerator_lock.acquire(timeout=0)
        lock.acquire(timeout=0)
    except Timeout:
        raise SystemExit(f'Another trainer owns {out}; refusing duplicate training')
    config_path=out/'config.json'
    if config_path.exists() and not args.resume: raise SystemExit('Existing training run; use --resume or a new --out-dir')
    resume_checkpoint=resolve_checkpoint(out/'last') if args.resume else None
    train_path=args.train_manifest.resolve(); val_path=ROOT/'data/manifest_val_dual.jsonl'
    train=load_manifest(train_path,limit=args.max_train_samples)
    validation=load_manifest(val_path,limit=args.max_val_samples)
    base_files=sorted({*args.model.glob('*.json'),*args.model.glob('*.safetensors'),*args.model.glob('merges.txt')})
    config={**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in {'resume','resume_run','skip_final_evaluation'}},
            'method':'decoder_input_soft_prompt','dtype':'float32','weight_decay':0,
            'effective_batch_size':args.batch_size*args.grad_accum,
            'training_utterances':len(train),'validation_utterances':len(validation),
            'train_manifest_sha256':sha256(train_path),'val_manifest_sha256':sha256(val_path),
            'base_model_sha256':{p.name:sha256(p) for p in base_files},
            'torch':torch.__version__,'transformers':transformers.__version__,'python':sys.version,
            'machine':platform.platform(),'dropout':'frozen backbone kept in eval mode; gradients enabled for soft prompt'}
    if args.resume:
        original_config=json.loads(config_path.read_text())
        runtime={'out_dir','save_every','device','machine','model','torch','python'}
        if {k:v for k,v in original_config.items() if k not in runtime}!={k:v for k,v in config.items() if k not in runtime}:
            raise SystemExit('Training configuration changed; use a new directory')
        config=original_config
    if not args.resume: write_json(config_path,config)
    processor=WhisperProcessor.from_pretrained(args.model,local_files_only=True)
    processor.tokenizer.set_prefix_tokens(language='en',task='transcribe',predict_timestamps=False)
    model=WhisperForConditionalGeneration.from_pretrained(args.model,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    model.generation_config.forced_decoder_ids=None; model.config.forced_decoder_ids=None
    if args.resume: model=load_soft_prompt(model,resume_checkpoint)
    else: model=attach_soft_prompt(model,args.num_tokens,args.seed)
    model.to(args.device).eval()
    max_new_tokens=min(440,model.config.max_target_positions-4-args.num_tokens)
    if max_new_tokens<1: raise SystemExit('Prompt leaves no generation budget')
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert len(trainable)==1 and trainable[0][1] is prompt_parameter(model)
    frozen_before=frozen_fingerprint(model)
    optimizer=torch.optim.AdamW([prompt_parameter(model)],lr=args.lr,weight_decay=0)
    groups_per_epoch=math.ceil(len(train)/config['effective_batch_size'])
    total_steps=groups_per_epoch*args.epochs
    def lr_scale(step):
        if args.warmup_steps and step<args.warmup_steps: return (step+1)/args.warmup_steps
        progress=(step-args.warmup_steps)/max(1,total_steps-args.warmup_steps)
        return 0.1+0.9*0.5*(1+math.cos(math.pi*min(1,max(0,progress))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    state={'epoch':0,'next_group':0,'global_step':0,'best_val_wer':float('inf'),'best_epoch':None,
           'training_seconds':0.0,'validation_seconds':0.0,'max_observed_mps_allocated_bytes':0,
           'started_at_utc':datetime.now(timezone.utc).isoformat(),'epoch_loss_sum':0.0,'epoch_tokens':0}
    if args.resume:
        saved=torch.load(resume_checkpoint/'training_state.pt',map_location='cpu',weights_only=True)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler']); state=saved['state']
        if saved['frozen_fingerprint']!=frozen_before: raise SystemExit('Frozen base changed since the checkpoint')
        if 'cpu_rng_state' in saved: torch.set_rng_state(saved['cpu_rng_state'])
        if args.device=='mps' and 'mps_rng_state' in saved: torch.mps.set_rng_state(saved['mps_rng_state'])
        if args.device=='cuda' and 'cuda_rng_state' in saved: torch.cuda.set_rng_state(saved['cuda_rng_state'])
    prompt_config={'seed':args.seed,'base_model_sha256':config['base_model_sha256'],
                   'base_model':str(args.model),'transformers':transformers.__version__,'max_new_tokens':max_new_tokens}
    def checkpoint(folder):
        payload={'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                 'state':state,'frozen_fingerprint':frozen_before,'cpu_rng_state':torch.get_rng_state()}
        if args.device=='mps': payload['mps_rng_state']=torch.mps.get_rng_state()
        if args.device=='cuda': payload['cuda_rng_state']=torch.cuda.get_rng_state()
        return publish_checkpoint(model,folder,{**prompt_config,'global_step':state['global_step'],
                                  'best_val_wer':state['best_val_wer'],'best_epoch':state['best_epoch']},payload)
    print(f'Trainable parameters: {prompt_parameter(model).numel():,}; frozen fingerprint: {frozen_before}',flush=True)
    print(f'{len(train)} train, {len(validation)} validation; {total_steps} optimizer updates; max_new_tokens={max_new_tokens}',flush=True)
    print(f'Device: {args.device}; checkpoint interval: {args.save_every} updates; resumed step: {state["global_step"]}',flush=True)
    with (out/'sessions.jsonl').open('a') as history:
        history.write(json.dumps({'started_at_utc':datetime.now(timezone.utc).isoformat(),
                                 'device':args.device,'machine':platform.platform(),
                                 'torch':torch.__version__,'python':sys.version,
                                 'resumed_step':state['global_step'],'save_every':args.save_every})+'\n')
    if not args.resume: checkpoint(out/'last')
    if not (args.max_train_samples or args.max_val_samples or args.skip_final_evaluation): update_experiment_table()
    stop_requested=False
    validating=False
    def request_stop(signum, frame):
        nonlocal stop_requested
        if validating:
            raise KeyboardInterrupt
        stop_requested=True
        print('Stop requested; finishing the current optimizer update and saving a checkpoint.',flush=True)
    original_handlers={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    normalizer=EnglishTextNormalizer(processor.tokenizer.english_spelling_normalizer)
    log=(out/'log.jsonl').open('a',buffering=1)
    encoder=loss=teacher=None
    while state['epoch']<args.epochs:
        epoch=state['epoch']
        order=torch.randperm(len(train),generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
        if args.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for group_index in range(state['next_group'],groups_per_epoch):
            synchronize(torch,args.device); started=time.perf_counter()
            chosen=order[group_index*config['effective_batch_size']:(group_index+1)*config['effective_batch_size']]
            rows=[train[i] for i in chosen]
            teacher=teacher_forcing_batch(model,processor.tokenizer,[r['text'] for r in rows],args.device)
            total_tokens=int((teacher['labels']!=-100).sum().item())
            optimizer.zero_grad(set_to_none=True)
            group_loss=0.0
            for begin in range(0,len(rows),args.batch_size):
                subset=rows[begin:begin+args.batch_size]
                audios=[load_audio(ROOT/r['audio'])[0] for r in subset]
                features=processor.feature_extractor(audios,sampling_rate=16000,return_tensors='pt').input_features.to(args.device)
                target={k:v[begin:begin+len(subset)] for k,v in teacher.items()}
                num_tokens=int((target['labels']!=-100).sum().item())
                with torch.no_grad(): encoder=model.model.encoder(features,return_dict=True)
                loss=model(encoder_outputs=encoder,**target,use_cache=False).loss
                if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss at step {state["global_step"]}')
                (loss*(num_tokens/total_tokens)).backward()
                group_loss+=float(loss.detach())*num_tokens
            gradient_norm=float(torch.nn.utils.clip_grad_norm_([prompt_parameter(model)],1.0))
            if not math.isfinite(gradient_norm): raise RuntimeError('Non-finite prompt gradient')
            optimizer.step(); scheduler.step()
            synchronize(torch,args.device)
            elapsed=time.perf_counter()-started
            state['global_step']+=1; state['next_group']=group_index+1
            state['training_seconds']+=elapsed
            state['epoch_loss_sum']+=group_loss; state['epoch_tokens']+=total_tokens
            if args.device=='mps':
                state['max_observed_mps_allocated_bytes']=max(state['max_observed_mps_allocated_bytes'],torch.mps.current_allocated_memory())
            record={'event':'train','epoch':epoch+1,'step':state['global_step'],'loss':group_loss/total_tokens,
                    'lr':scheduler.get_last_lr()[0],'gradient_norm':gradient_norm,'seconds':elapsed,
                    'training_seconds':state['training_seconds'],'examples':len(rows),
                    'mps_observed_allocated_bytes':state['max_observed_mps_allocated_bytes']}
            log.write(json.dumps(record)+'\n')
            if state['global_step']%10==0 or state['global_step']==1:
                print(f"epoch={epoch+1} step={state['global_step']}/{total_steps} loss={record['loss']:.4f} lr={record['lr']:.6g} seconds/update={elapsed:.2f}",flush=True)
            if state['global_step']%args.save_every==0 or stop_requested: checkpoint(out/'last')
            if stop_requested:
                log.close()
                print(f'Saved step {state["global_step"]}. Resume with --resume-run {out}',flush=True)
                return
        synchronize(torch,args.device); started=time.perf_counter()
        if args.device == 'cuda':
            state['peak_train_cuda_bytes'] = max(state.get('peak_train_cuda_bytes', 0), torch.cuda.max_memory_allocated())
        checkpoint(out/'last')  # Resume validation from exactly the same prompt.
        val_out=out/f'validation_epoch_{epoch+1}'
        val_protocol={'prompt_sha256':hashlib.sha256(prompt_parameter(model).detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                      'base_model_sha256':config['base_model_sha256'],'manifest_sha256':sha256(val_path),
                      'selected_utterances':len(validation),'device':args.device,'dtype':'float32',
                      'batch_size':args.eval_batch_size,'num_beams':1,'max_new_tokens':max_new_tokens,
                      'normalizer':'english','transformers':transformers.__version__}
        resume_validation=prepare_validation_directory(val_out,val_protocol)
        val_args=argparse.Namespace(resume=resume_validation,batch_size=args.eval_batch_size,device=args.device,
                                   num_beams=1,max_new_tokens=max_new_tokens)
        validating=True
        try:
            metrics=evaluate_dataset('l2_val_dual',validation,val_out,model,processor,normalizer,torch,val_args,torch.float32)
        except KeyboardInterrupt:
            log.close()
            print(f'Validation interrupted; cached predictions retained. Resume with --resume-run {out}',flush=True)
            return
        finally:
            validating=False
        synchronize(torch,args.device)
        state['validation_seconds']+=time.perf_counter()-started
        value=metrics['wer_percent']
        record={'event':'validation','epoch':epoch+1,'step':state['global_step'],'wer_percent':value,
                'training_loss':state['epoch_loss_sum']/state['epoch_tokens']}
        log.write(json.dumps(record)+'\n'); print(json.dumps(record),flush=True)
        state['epoch']=epoch+1; state['next_group']=0; state['epoch_loss_sum']=0.0; state['epoch_tokens']=0
        if value<state['best_val_wer']:
            state['best_val_wer']=value; state['best_epoch']=epoch+1
            publish_checkpoint(model,out/'best',{**prompt_config,'global_step':state['global_step'],
                                                 'best_val_wer':value,'best_epoch':epoch+1})
        checkpoint(out/'last')
    log.close()
    for sig,handler in original_handlers.items(): signal.signal(sig,handler)
    frozen_after=frozen_fingerprint(model)
    if frozen_after!=frozen_before: raise RuntimeError('Frozen backbone weights changed')
    summary={**state,'status':'trained','trainable_parameters':prompt_parameter(model).numel(),
             'frozen_parameters':sum(p.numel() for p in model.parameters() if not p.requires_grad),
             'frozen_fingerprint_before':frozen_before,'frozen_fingerprint_after':frozen_after,
             'max_new_tokens':max_new_tokens,'checkpoint_bytes':(resolve_checkpoint(out/'best',training=False)/'soft_prompt.safetensors').stat().st_size,
             'execution_sessions':[json.loads(line) for line in (out/'sessions.jsonl').read_text().splitlines()],
             'finished_training_at_utc':datetime.now(timezone.utc).isoformat(),'config':config}
    write_json(out/'train_summary.json',summary)
    del encoder,loss,teacher,model,optimizer
    if args.device=='mps': torch.mps.empty_cache()
    if not args.skip_final_evaluation:
        baseline_dir=ROOT/f'results/baseline_whisper-small_{args.device}_fp32_tokens{max_new_tokens}'
        suffix='' if args.device==config['device'] else f'_{args.device}_fp32'
        adapted_dir=ROOT/'results'/(out.name+suffix)
        common=[sys.executable,str(ROOT/'scripts/eval_whisper.py'),'--model',str(args.model),'--offline',
                '--device',args.device,'--dtype','float32','--batch-size',str(args.eval_batch_size),
                '--max-new-tokens',str(max_new_tokens),'--sets','l2_test','ls_test']
        for directory,extra in [(baseline_dir,['--run-name',f'Whisper-small matched baseline ({max_new_tokens} tokens)']),
                                (adapted_dir,['--soft-prompt',str(out/'best'),'--run-name',out.name,
                                              '--baseline-summary',str(baseline_dir/'summary.json')])]:
            command=common+['--output-dir',str(directory)]+extra
            if (directory/'run_config.json').exists(): command+=['--resume']
            subprocess.run(command,cwd=ROOT,check=True)
        summary['status']='complete'; summary['evaluation_summary']=str(adapted_dir/'summary.json')
        summary['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        write_json(out/'train_summary.json',summary)
    if not (args.max_train_samples or args.max_val_samples or args.skip_final_evaluation): update_experiment_table()
    print('Training summary:',out/'train_summary.json',flush=True)


if __name__=='__main__':
    main()
