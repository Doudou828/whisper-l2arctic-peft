# Offline Whisper-small inference and WER evaluation

The single evaluation entry point is `scripts/eval_whisper.py`. It combines the team's PEFT adapter loading with the local evaluator's CUDA/MPS/CPU support, cached predictions, provenance checks, and English reports. Historical GPU and MPS outputs remain unchanged as experiment records.

## Environment

Create an isolated environment in the project root. This evaluator uses an already downloaded local model and does not require a training framework or ffmpeg:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eval.txt
```

Alternatively, use `uv venv .venv` and `uv pip install --python .venv/bin/python -r requirements-eval.txt`. The lock file records the packages installed for B001; it is not a cross-platform training environment.

Raw audio, local models, generated manifests, and virtual environments are excluded from Git. On this Mac they have been moved into the cloned `whisper-l2arctic-peft/` repository, which is now the development root. On a new machine, prepare L2-ARCTIC under `l2arctic_release_v5.0/`, run `split_l2arctic.py` followed by `split_l2arctic_dual.py`, and use `prepare_librispeech.py` for source manifests and audio. Place the base model and processor files under `models/whisper-small/`.

## Running evaluation

By default, the evaluator loads `models/whisper-small` and evaluates L2-ARCTIC dual test (1,011 utterances) and LibriSpeech test-clean (2,620 utterances):

```bash
python scripts/eval_whisper.py
```

The legacy CLI aliases `--sets`, `--out_dir`, `--batch_size`, and `--num_beams` remain supported. Set aliases are `l2_val`, `l2_test`, `ls_dev`, and `ls_test`. Unlike the old GPU-only evaluator, `--max_samples` now takes the first N records and is for smoke tests only.

B001 used `--batch-size 8`; see `EXPERIMENTS.md` for the actual configuration and results. The default batch size is 4 for new experiments. Do not change parameters within an existing run directory.

Device selection is automatic: CUDA, then MPS, then CPU. Default precision is FP16 on CUDA and FP32 on MPS/CPU. If memory is limited, use `--batch-size 1`. Default input paths are resolved relative to the script's project root, independently of the launch directory.

Keep smoke tests separate from full experiments:

```bash
python scripts/eval_whisper.py --max-samples 2 --output-dir results/smoke_whisper_small
```

After interruption, use the original arguments plus `--resume`; completed predictions will be reused. For B001 (model relocation is accepted only when all model and manifest hashes still match):

```bash
python scripts/eval_whisper.py --batch-size 8 \
  --output-dir results/baseline_whisper-small_mps_fp32 --resume
```

Supplemental seen-prompt evaluation requires a separate directory:

```bash
python scripts/eval_whisper.py --datasets l2_test_seen_prompts --output-dir results/baseline_seen_prompts
```

Other supported sets include `l2_test_speaker_only`, `l2_val_dual`, and `libri_dev_clean`. Training data and replay buffers are not evaluated by default.

## Evaluation protocol

- Primary metric: corpus WER, `100 * (S + D + I) / N_reference_words`, rather than mean utterance WER.
- Default normalization: Whisper **EnglishTextNormalizer**, applied to references and hypotheses, including case, punctuation, numbers, contractions, and spelling normalization.
- `--normalizer basic` is available for legacy BasicTextNormalizer comparisons. Re-evaluate all relevant models under that setting; do not mix WERs from the two normalizers.
- English transcription, greedy decoding by default (one beam), no sampling, and no reference-text prompts. Keep any `--num-beams` changes consistent across methods.
- Recordings are decoded independently. Short-form generation allows up to 440 new tokens; reaching the limit produces a warning count.
- Audio is downmixed to mono and resampled to 16 kHz using polyphase resampling. Nine test-clean recordings exceed 30 seconds and use individual native long-form generation with timestamps, without silent truncation. Short recordings are batched.
- An unadapted model provides baseline WER only. Target gain and source forgetting require comparison with an adapted model.

## Outputs

The default output directory for new runs is `results/baseline_unified/`. The saved Apple M5 B001 run is in `results/baseline_whisper-small_mps_fp32/`. Each run contains:

- `RESULTS.md`: English result tables, per-accent results, and settings.
- `summary.json`: aggregate/grouped WER, error counts, timing, dependency versions, and file hashes.
- `run_config.json`: fixed protocol for resumption.
- `<dataset>.predictions.jsonl`: per-utterance reference, hypothesis, normalized text, S/D/I, and duration.
- `<dataset>.metrics.json`: overall metrics and breakdowns by accent and speaker.

Inference allocations are not training-memory measurements. MPS allocations are sampled after batches and are not exact peaks. Timing includes loading audio, preprocessing, and generation, but excludes loading the model. RTF is evaluation time divided by audio duration. Resumption retains the timing recorded for completed batches; start a new directory when changing hardware or parameters.

A complete local adapted checkpoint can be passed through `--model`:

```bash
python scripts/eval_whisper.py --model models/adapted_whisper_small --run-name adapted \
  --output-dir results/adapted \
  --baseline-summary results/baseline_whisper-small_mps_fp32/summary.json
```

For an unmerged LoRA checkpoint, install a compatible `peft` package in the evaluation environment and use:

```bash
python scripts/eval_whisper.py --adapter runs/my_lora/best \
  --sets l2_test ls_test --batch_size 8 --out_dir results/my_lora_eval
```

The loader merges supported adapters for inference and records adapter configuration/weight hashes. The checked-in `runs/` directories contain configurations only; restore the actual weights before evaluation. Prompt/prefix adapters need dedicated generation support and are explicitly rejected by this merge-based loader. The local model is used by default when available; `--model openai/whisper-small` explicitly selects a Hub model, and `--offline` prevents downloads.

New summaries use `protocol` and `datasets` fields, with canonical dataset names such as `l2_test_dual`. The original GPU `summary.json` files use a legacy `config`/`results` schema and are preserved. Automatic comparison requires the new schema; use a new output directory to establish a baseline under the unified protocol rather than overwriting historical results. Bootstrap 95% WER intervals (1,000 utterance resamples, seed 18781) are included in newly evaluated dataset metrics.

Custom shallow input prompts trained by `scripts/train_soft_prompt.py` use
`--soft-prompt`, rather than the merge-based `--adapter` path:

```bash
python scripts/eval_whisper.py --offline --device mps --dtype float32 \
  --sets l2_test ls_test --batch-size 8 --max-new-tokens 424 \
  --output-dir results/baseline_whisper-small_mps_fp32_tokens424
python scripts/eval_whisper.py --offline --device mps --dtype float32 \
  --soft-prompt runs/soft_prompt_decoder_p20_lr1e-3_mps/best \
  --sets l2_test ls_test --batch-size 8 --max-new-tokens 424 \
  --run-name soft_prompt_decoder_p20_lr1e-3_mps \
  --output-dir results/soft_prompt_decoder_p20_lr1e-3_mps \
  --baseline-summary results/baseline_whisper-small_mps_fp32_tokens424/summary.json
```

The trainer runs both commands automatically unless `--skip-final-evaluation`
is selected. Training and resume support CUDA, MPS, or CPU; `--device auto`
prefers CUDA, then MPS. Resume after interruption with `--resume-run runs/<name>`.
For a 20-vector prompt, 424 new tokens plus the prompt and controls
fit within 448 positions. Both models must use this same limit for comparison.
The evaluator verifies the base-model hashes in the prompt configuration and
records hashes of the prompt configuration and weights. Native generation inserts
the same input prompt at the start of every long-form segment. No target
transcripts are supplied at inference.

Comparisons use percentage points: `target_gain_pp = baseline_target_WER - adapted_target_WER`; `source_forgetting_pp = adapted_source_WER - baseline_source_WER`. Manifest hashes, normalization, and key decoding settings are checked for consistency.

## Verification

```bash
python -m unittest -v test_eval_whisper.py
```

Tests cover corpus WER, empty hypotheses, 44.1 kHz resampling, manifest validation, interrupted-run recovery, comparison signs, and long-form decoding without truncation.

### Full SFT checkpoints

Use `--model models/whisper-small --full-checkpoint runs/<run>/best` for a full
SFT model. The evaluator resolves the durable snapshot pointer, checks its
checksums and training-base hashes, loads the original processor and trained
full model, and records both base and adapted hashes. Keep `--max-new-tokens 424`
when comparing with the matched soft-prompt baseline. This reuses the same
normalization, corpus WER and native long-form evaluation code.
