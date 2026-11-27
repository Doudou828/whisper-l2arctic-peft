# Whisper-small joint LoRA pilot

## Experiment scope

The completed pilot trained a rank-32 joint attention adapter on Whisper-small and selected global and per-attention scales on the L2-ARCTIC and LibriSpeech development sets. With scales fixed, the grouped policy averaged 12.381% held-out L2 WER across seeds 18781, 18782 and 18783. The global policy averaged 12.976%, and the matched unadapted model scored 15.321%.

The repository includes the follow-up training and analysis code for encoder controls, paired source replay, the 10/30/100% data grid, and three sequential accent groups. See the [WSL setup](WSL_RUN.md) and the commands below. The original historical inputs came from repository revision `5c7b7a63c5a716d0c7f81fb57204e7edc3dc477f`.

### Completed control measurement

Seven archived encoder LoRA models and their matched L4 base were scored against the same 1,007 L2 validation and 2,703 LS dev-clean recording IDs and normalized references. Corpus WER was recomputed as 100 × total archived word errors / total reference words. The selection used development data only.

| Allowed increase in LS dev-clean WER | Selected rank at LR 2e-5 | L2 val WER | LS dev-clean WER | Observed LS increase |
|---:|---:|---:|---:|---:|
| +0.10 pp | 8 | 9.806% | 3.478% | +0.055 pp |
| +0.25 pp | 32 | 9.627% | 3.664% | +0.241 pp |
| +0.50 pp | 32 | 9.627% | 3.664% | +0.241 pp |

The matched base scored 11.353% / 3.423%. The results establish practical references for the next fit. All candidates in this historical selection trained only encoder LoRA components, including FFNs. This historical selection used dev-clean as its source metric. The script writes its outputs to `results/archived_encoder_controls/`. Reproduce with `python scripts/score_archived_controls.py`, which needs only the standard library.

## Run the joint pilot

Run from the extracted project directory in an environment with compatible CUDA PyTorch, PEFT and the dependencies in `requirements-eval.txt`. The completed joint pilot used Transformers 4.57.1 and PEFT 0.22.0. Restore a Hugging Face Whisper-small snapshot with weights and tokenizer/processor files in `models/whisper-small/` or pass its path to `--model`.

Restore the team audio and `data/` manifests with working audio paths. Given the raw L2-ARCTIC v5.0 release, place the extracted corpus at `l2arctic_release_v5.0/` and run `python split_l2arctic.py` followed by `python split_l2arctic_dual.py`. Given an unpacked LibriSpeech corpus, use the following to build the two source development manifests offline.

```bash
python prepare_librispeech.py --subsets val dev-other --librispeech-root /path/to/LibriSpeech
python scripts/run_joint_pilot.py --model models/whisper-small --check
python scripts/run_joint_pilot.py --model models/whisper-small --seed 18781
```

The runner checks the 9,411/1,007/1,011 L2 partition and archived reference IDs, trains one attention-only rank-32 adapter, audits the three attention groups, and evaluates 11 unique scale tuples on development data. It compares seven global and seven grouped settings, three shared. The primary source tolerance is +0.25 absolute WER points on **each** LS development split. `--clean-only` requests a separate clean-only pilot. `--microbatch 4` keeps an effective target batch of 16 through gradient accumulation. Use `--num-workers 0` on Windows. Use a fresh output directory for a changed configuration.

The default full-development output is under `runs/joint-pilot-18781-clean-other/`. A successful run produces `pilot_results.json` with each scale tuple and the selected global and grouped policies. If training again chooses step zero, the runner retains that result and stops the gate sweep. Repeat seeds and held-out test decoding follow a viable development pilot and a locked scale choice.

## Paired encoder-adapter replay

This secondary comparison requires the AdapterHub `adapters` dependency, the 1,000-recording replay manifest, and the source test ID manifest for the disjointness check. Both arms start from the same Whisper-small snapshot and use the same target recording order, effective batch 16, 1,764 updates, seed, and checkpoint schedule. The replay arm draws four additional source recordings per update. The transcript loss is 0.8 × target mean plus 0.2 × source mean. Recordings longer than the 30-second training window are excluded and listed, with the resulting eligible buffer size and exposure recorded.

```bash
python scripts/train_adapter.py --out_dir runs/paired_A0 --model models/whisper-small --placement encoder --bottleneck_dim 64 --lr 1e-4 --batch_size 16 --grad_accum 1 --max_steps 1764 --patience 0 --eval_every 200 --seed 18781 --num_workers 0
python scripts/train_adapter.py --out_dir runs/paired_A1 --model models/whisper-small --placement encoder --bottleneck_dim 64 --lr 1e-4 --batch_size 16 --grad_accum 1 --max_steps 1764 --patience 0 --eval_every 200 --seed 18781 --num_workers 0 --replay_set ls_replay --replay_batch_size 4 --replay_weight 0.2
```

Evaluate the two selected checkpoints with `scripts/eval_whisper.py --adapter runs/paired_A0/best` and `--adapter runs/paired_A1/best` in separate output directories, supplying the same base via `--model` and explicit `--datasets l2_val_dual libri_dev_clean libri_dev_other`. The default evaluator datasets are test sets. Evaluate test audio only after the development choices are locked.


## Reproduce the follow-up runs

Start from the project root on Linux or WSL. Prepare the model, the canonical L2 manifests, both LibriSpeech development and test splits, and the 1,000-recording LibriSpeech replay manifest. The pilot uses `.pilot-venv`. The paired adapter uses `.adapter-venv` with AdapterHub 1.3.0 and Transformers 4.57.6. Install the plotting dependencies for both environments when generating reports. The data-amount evaluator loads PEFT 0.22.0 alongside the AdapterHub environment from the following directory.

```bash
.adapter-venv/bin/python -m pip install --no-deps --target .pilot-cache/fraction_eval_dependencies 'peft==0.22.0'
```

Run the pilot above before starting the follow-ups. The commands below are in dependency order. Each writes to its own directory under `runs/`.

```bash
python3 scripts/prepare_followup_manifests.py
.pilot-venv/bin/python scripts/run_fixed_confirmation.py
.pilot-venv/bin/python scripts/summarize_confirmation.py
.adapter-venv/bin/python runs/paired_adapter_18781/run.py
.pilot-venv/bin/python scripts/run_proposal_sequence.py
.pilot-venv/bin/python scripts/run_encoder_controls.py freeze
.pilot-venv/bin/python scripts/run_encoder_controls.py train-evaluate
.pilot-venv/bin/python scripts/run_encoder_controls.py analyze
python3 scripts/run_data_efficiency.py
.adapter-venv/bin/python scripts/summarize_data_efficiency.py
.pilot-venv/bin/python scripts/report_proposal.py
```

The data grid reuses the matching 100% pilot LoRA and target-only adapter fits. Sequential learning scores all three accent groups and both LibriSpeech conditions after each stage. The final report includes the per-seed paired intervals, target and source WER, training costs, and a reproducibility archive. Set `WHISPER_REPORT_DIR` to choose its output directory.
