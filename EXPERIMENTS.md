# Experiment log

## P001 — Shallow decoder-input soft prompt (Apple M5)

- Status: **Completed; full predictions and error counts independently verified.**
  Launch date: November 11, 2026. Run: `runs/soft_prompt_decoder_p20_lr1e-3_mps/`.
- Method: 20 learned vectors after SOT and before English/task controls, at the
  decoder input only. No per-layer key/value prefixes. All 241,734,912 original
  parameters are frozen; only **15,360** prompt parameters are trained (0.00635%
  of the base-model parameter count).
- Training: full dual training split (9,411 utterances, about 9.35 hours);
  validation: full dual validation split (1,007 utterances). Speaker and prompt
  separation follow `DATA_SPLIT_README.md`.
- Apple M5 16 GB, MPS FP32; microbatch 4, gradient accumulation 4, effective
  batch 16; 3 epochs, 589 updates per epoch, 1,767 updates total.
- AdamW, learning rate 1e-3, warmup 50 updates, cosine decay to 0.1 of initial
  rate, weight decay 0, gradient clipping 1.0, seed 18781. Frozen backbone in
  evaluation mode; no SpecAugment/dropout. Seeded text-embedding initialization.
- Select the best epoch using validation corpus WER only. Checksummed snapshots
  are published every 10 updates and around validation; `last/` points to the
  newest durable training state and one previous complete snapshot is retained.
- After training: automatically evaluate a matched original baseline and the
  selected prompt on all 1,011 L2 dual test and 2,620 LibriSpeech test-clean
  utterances. English normalization, greedy English transcription, FP32 batch 8,
  independent recordings and native long-form decoding. Both use a **424-token**
  generation budget; B001's 440-token outputs are retained as historical results.
- Matched baseline output: `results/baseline_whisper-small_mps_fp32_tokens424/`.
  Adapted output: `results/soft_prompt_decoder_p20_lr1e-3_mps/`. The latter's
  generated `RESULTS.md` records WER, target gain and source forgetting in
  percentage points; `summary.json` includes S/D/I, confidence intervals,
  per-accent results and provenance.
- Training summary records duration, validation history in `log.jsonl`, prompt
  checkpoint size and maximum MPS allocation **observed after updates**. This
  allocation is not the true memory peak or total unified-memory use. Frozen
  backbone fingerprints are compared before and after training.
- Verification before launch: 11 automated tests passed; a real MPS smoke run
  completed training, saving and validation. Smoke WER is not a project result.
  An initial diagnostic with prompts after all control tokens was discarded
  after it disrupted generation; the formal run uses the placement above.

The initial process used a 100-update interval. It was restarted from step 100
with the same training hyperparameters to enable atomic snapshots every 10
updates; session metadata records the restart. A few updates beyond the old
checkpoint were repeated. Reproduce using the soft prompt command in `README.md`;
use `--resume-run runs/soft_prompt_decoder_p20_lr1e-3_mps --save-every 10`
after interruption of this legacy-config run. Later hyperparameter runs must have new output directories and
be selected using validation data. This is a single-seed first configuration,
not a completed hyperparameter search.

### P001 completed results

The selected prompt is from **epoch 2**, chosen by validation WER alone. Validation
WER was 10.489746%, 10.400090%, and 12.081139% at epochs 1, 2, and 3 respectively.
The final epoch reduced average teacher-forcing loss but worsened generation WER;
its checkpoint was not used for test evaluation.

| Model | L2 dual test WER (%) | LS test-clean WER (%) | Target gain (pp) | Source forgetting (pp) |
|---|---:|---:|---:|---:|
| Matched original Whisper-small, 424-token limit | 15.298549 | 3.385068 | — | — |
| P001 soft prompt, lr 1e-3, best epoch 2 | 13.470699 | 3.424670 | 1.827850 | 0.039602 |

All 1,011 L2 and 2,620 LibriSpeech predictions were verified against manifest IDs
and references. Independent JiWER recomputation reproduced WER and S/D/I exactly:
L2 N=9,027, S=975, D=80, I=161; LibriSpeech N=53,027, S=1,378, D=223, I=215.
All nine LibriSpeech recordings longer than 30 seconds were decoded in full.
Neither domain recorded generation-limit warnings. The matched 424-token baseline
has the same WER as B001, but remains a separate measured run.

Training updates took 10,013.40 seconds (2.781 hours), and validation took
1,131.46 seconds (18.86 minutes). The selected prompt weights occupy 61,528 bytes.
Maximum MPS allocation observed after an update was 995,678,976 bytes (0.927 GiB);
this is not a true peak or total process memory measurement. Frozen-backbone
fingerprints matched exactly before and after training. These results show target
improvement with a small measured source degradation for this run; they do not
establish statistical significance or robustness across seeds.

Full metrics, per-accent results and bootstrap intervals are in
`results/soft_prompt_decoder_p20_lr1e-3_mps/RESULTS.md` and `summary.json`.

## P002 — Lower learning rate, shallow soft prompt (Apple M5)

- Status: **Completed; full predictions, provenance and error counts independently verified.**
- Run: `runs/soft_prompt_decoder_p20_lr5e-4_mps/`.
- Change from P001: learning rate **5e-4**, reduced from 1e-3. This choice is based
  on P001's validation-WER deterioration in epoch 3, not on test-set ranking.
- Start from the same original Whisper-small and the same seeded prompt
  initialization; do not continue optimizing the P001 adapted checkpoint.
- Keep P001's 20 prompt vectors, seed 18781, training/validation data, FP32 MPS,
  effective batch 16 (4 x 4), 3 epochs, 50 warmup updates, AdamW, no weight decay,
  gradient clipping, cosine schedule and frozen-backbone mode unchanged.
- Checkpoint every 10 updates. Select the best epoch using full validation WER.
- Reuse the already completed matching 424-token baseline through checked resume;
  evaluate P002 on both test domains after training. Do not rerun baseline audio
  inference or overwrite P001's results.
- The trainer automatically writes `RESULTS.md`, `summary.json`, per-utterance
  predictions and the run comparison table in this document after completion.

```bash
.venv/bin/python -u scripts/train_soft_prompt.py \
  --out-dir runs/soft_prompt_decoder_p20_lr5e-4_mps \
  --device mps --num-tokens 20 --lr 5e-4 --epochs 3 \
  --batch-size 4 --grad-accum 4 --eval-batch-size 8 --warmup-steps 50 \
  --save-every 10
```

Recovery verification: 13 automated tests passed, including damaged-snapshot
fallback and exact optimizer/scheduler continuation. A fresh CPU smoke run saved
versioned snapshots, selected a best prompt and generated a summary; the unified
evaluator loaded its `best/` pointer successfully. The smoke run was also reloaded
on MPS after its two training updates had completed. CUDA is supported by the
device-selection and checkpoint-loading code but has not been exercised on this
Mac. Smoke metrics are excluded from formal results.

### P002 completed results

The selected prompt is from **epoch 2**. Full validation WER was 10.534574%,
10.433711%, and 10.456125% at epochs 1, 2, and 3. All 1,007 validation records
were included at each epoch. P001 remains the selected configuration because its
best validation WER (10.400090%) is lower; test rankings do not select the run.

| Model | L2 dual test WER (%) | LS test-clean WER (%) | Target gain (pp) | Source forgetting (pp) |
|---|---:|---:|---:|---:|
| Matched original Whisper-small, 424-token limit | 15.298549 | 3.385068 | — | — |
| P002 soft prompt, lr 5e-4, best epoch 2 | 13.958126 | 3.424670 | 1.340423 | 0.039602 |

Independent JiWER recomputation verified all 1,011 L2 and 2,620 LibriSpeech
predictions, with exact manifest IDs, references and audio paths. Error counts:
L2 N=9,027, S=993, D=84, I=183; LibriSpeech N=53,027, S=1,394, D=213, I=209.
All nine LibriSpeech recordings longer than 30 seconds were included. Neither
domain had generation-limit warnings. Base-model hashes, manifests and decoding
settings match P001 and the 424-token baseline. The two prompts have identical
aggregate LS WER but different S/D/I counts and predictions.

Training updates took 10,906.13 seconds (3.029 hours); validation took 1,062.44
seconds (17.71 minutes). Final L2/LS evaluation took 329.51/1,435.99 seconds.
The selected prompt weights occupy 61,528 bytes. Maximum MPS allocation observed
after an update was 996,203,264 bytes (0.928 GiB); this is neither the true peak
nor total unified-memory/process use. Frozen-backbone fingerprints matched before
and after training. Both runs use one seed, so these measurements do not establish
a statistically reliable ordering across seeds.

The formal runs predate validation-cache metadata. Their complete validation
outputs, checkpoint selection and final prompt hashes were independently checked.
Future/resumed runs also check prompt and data provenance before reusing a
validation cache. All 15 evaluator/prompt/checkpoint unit tests passed before merge.

## B001 — Original Whisper-small baseline (Apple M5 reproduction)

- Status: **Completed; full results verified.**
- Date and time: November 10, 2026, 10:30:47–10:54:46 (America/New_York).
- Hardware: Apple M5, 16 GB unified memory, PyTorch MPS.
- Model: local `models/whisper-small`, without fine-tuning.
- Loaded parameters: 241,734,912, counting unique PyTorch parameters.
- Target domain: L2-ARCTIC dual test, 1,011 utterances, approximately 1.02 hours.
- Source evaluation domain: LibriSpeech test-clean, 2,620 utterances, approximately 5.40 hours.
- Primary metric: normalized corpus WER (%), with S/D/I, per-accent WER, and inference cost.
- Target gain and source forgetting: this run establishes a baseline; adaptation experiments are needed to compute them.
- Normalization: Whisper EnglishTextNormalizer, applied identically to references and hypotheses.
- Decoding: English transcription, greedy (one beam), no sampling, `max_new_tokens=440`; no reference transcripts or ARCTIC PROMPTS as hints, and no text context carried between recordings.
- Audio: downmixed to mono and resampled to 16 kHz. The nine LibriSpeech recordings longer than 30 seconds used individual native long-form decoding, without 30-second truncation.
- Precision and batching: FP32, batch size 8.
- Full output: `results/baseline_whisper-small_mps_fp32/`.

### Main results

WER = 100 × (substitutions S + deletions D + insertions I) / reference words N. Counts are pooled across the corpus; utterance WERs are not averaged.

| Model | Test set | Utterances | Audio hours | N | S | D | I | WER (%) | Evaluation minutes | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Whisper-small | L2-ARCTIC dual test | 1,011 | 1.024 | 9,027 | 1,125 | 87 | 169 | **15.299** | 6.25 | 0.102 |
| Original Whisper-small | LibriSpeech test-clean | 2,620 | 5.403 | 53,027 | 1,296 | 297 | 202 | **3.385** | 17.71 | 0.055 |

Evaluation across both domains took approximately **23.96 minutes**, including audio loading, resampling, feature extraction, and generation, but excluding model loading. The full command took approximately 24 minutes. RTF = evaluation seconds / audio seconds; lower is faster.

The maximum MPS allocation observed after a batch was 972,347,392 bytes (approximately 0.906 GiB). This is neither an exact peak nor total process memory or training memory, and should not be used to estimate fine-tuning memory requirements.

### Relationship to the team's GPU baseline

The existing team baseline and LoRA experiments remain in their original directories. B001 is an independent reproduction, not a replacement or an average of the two baselines.

| Baseline run | Device / precision | L2 dual test WER (%) | LibriSpeech test-clean WER (%) |
|---|---|---:|---:|
| Team baseline: `results/baseline_whisper-small/` | NVIDIA L4 / FP16 | 15.331782 | 3.388840 |
| B001: `results/baseline_whisper-small_mps_fp32/` | Apple M5 MPS / FP32 | 15.298549 | 3.385068 |
| Absolute difference (percentage points) | | 0.033234 | 0.003772 |

Both runs have matching test sample IDs and raw reference transcripts, as well as the same test-set sizes and normalized reference-word totals. The differences are small; hardware, numerical precision, software versions, and generation settings differ, so these records alone do not isolate their cause. The team evaluator does not explicitly set the same token limit or all the long-form options used by B001. Its Colab workflow also includes offline L2-ARCTIC resampling, whereas B001 resamples during loading. Matching summary counts do not establish that all inputs and settings are identical.

Use the team's GPU baseline for the existing GPU LoRA comparisons. Use B001 for adapted models evaluated with the B001 protocol. Do not average baselines or switch baselines between methods; establish one consistent evaluation protocol for the final method ranking.

### L2-ARCTIC results by accent

| First-language background | Test speaker | Utterances | WER (%) |
|---|---|---:|---:|
| Arabic | SKA | 151 | 22.829 |
| Hindi | ASI | 172 | 6.888 |
| Korean | HJK | 172 | 6.888 |
| Mandarin | BWC | 172 | 18.371 |
| Spanish | MBMPS | 172 | 9.032 |
| Vietnamese | TLV | 172 | 28.785 |

There is only one test speaker per accent. These differences are confounded with speaker identity and do not establish a reliable population-level accent difficulty ranking. Test prompts are unseen relative to the adaptation training split; this does not establish that they were absent from Whisper pretraining.

### Comparison rules for subsequent experiments

- Target gain (percentage points) = **15.298548798050293 − adapted L2 dual test WER (%)**.
- Source forgetting (percentage points) = **adapted LibriSpeech test-clean WER (%) − 3.3850679842344467**.
- Larger target gain and smaller source forgetting are preferable. Negative source forgetting means improvement on the source evaluation set.
- These equations apply to comparisons against B001 under its protocol. Use the separate GPU baseline for the existing GPU experiments.
- The original model has not been adapted; this run does not measure the effectiveness of forgetting mitigation.
- Keep test manifests, normalization, and decoding settings fixed. Use validation sets for hyperparameter selection.
- B001 does not include seen-prompt, speaker-only, validation-set, or test-other evaluation. Record extensions in separate output directories.

### Reproduction commands

Run from the project root:

```bash
.venv/bin/python -u scripts/eval_whisper.py --batch-size 8 \
  --output-dir results/baseline_whisper-small_mps_fp32
```

For an existing run, add `--resume` to reuse completed predictions and regenerate summaries. Use a different `--output-dir` for a new experiment.

To evaluate an adapted model exported as a complete local Hugging Face Whisper checkpoint:

```bash
.venv/bin/python scripts/eval_whisper.py --model models/adapted_whisper_small \
  --batch-size 8 --run-name adapted --output-dir results/adapted \
  --baseline-summary results/baseline_whisper-small_mps_fp32/summary.json
```

The unified evaluator also accepts unmerged LoRA checkpoints through `--adapter`, provided the actual adapter weights and a compatible PEFT package are available. Prompt/prefix checkpoints require additional loading and generation support; they cannot generally be merged this way. The evaluator checks manifest hashes and key protocol fields before computing comparisons.

### Environment and result files

- Python 3.14.7; PyTorch 2.15.0; Transformers 4.57.1; JiWER 4.0.0.
- SciPy 1.18.1; SoundFile 0.13.1; NumPy 2.5.4.
- Dependencies: `requirements-eval.txt`; installed package versions: `requirements-eval-lock.txt`.
- `results/baseline_whisper-small_mps_fp32/RESULTS.md`: generated result tables.
- `results/baseline_whisper-small_mps_fp32/summary.json`: full-precision metrics, configuration, dependency versions, and model/manifest SHA-256 hashes.
- `results/baseline_whisper-small_mps_fp32/*.predictions.jsonl`: all 3,631 predictions, references, normalized transcripts, and error counts.
- `results/baseline_whisper-small_mps_fp32/*.metrics.json`: overall and grouped metrics.
- `results/baseline_whisper-small_mps_fp32/run.log`: complete evaluation log.
- `EVALUATION_README.md`: usage and resumption instructions.

### Completed verification

- Six automated tests passed, covering corpus WER, empty hypotheses, resampling, manifest validation, interrupted-run recovery, comparison signs, and long-form decoding without truncation.
- Real inference on two samples per domain, resumption, and an independent 31.65-second recording check passed. Smoke tests are not formal results.
- All 3,631 prediction IDs matched their manifests, with no missing or duplicate IDs.
- Reference transcripts, audio paths, and manifest SHA-256 hashes matched the run configuration.
- Independently recomputing JiWER from all normalized references and hypotheses reproduced both domains' WER and S/D/I totals exactly.
- All nine LibriSpeech recordings longer than 30 seconds had predictions. No short-form generation-limit warnings were recorded.

### Repository integration (November 11, 2026)

Data, local models, and the Python environment were moved into the cloned `whisper-l2arctic-peft/` development directory. The two evaluation entry points were consolidated into `scripts/eval_whisper.py`; there is no separate root-level evaluator. Commands above use the unified entry point. The original B001 prediction, metric, configuration, and log files retain their measured values and historical model paths. English Markdown reports were regenerated from saved summaries without rerunning the full baseline.

Migration validation passed: eight automated tests, all local manifest audio paths, matching IDs and raw references across both baseline runs, independent recomputation of saved B001 error counts, real MPS inference and resumption on two utterances per domain, and loading/merging an untrained zero-update LoRA adapter. Adapter verification used PEFT 0.21.2; no fine-tuning was performed. Smoke outputs are local diagnostics and are excluded from Git.

<!-- soft-prompt-results:start -->
## Soft prompt run comparison (automatically updated)

All runs select checkpoints by validation WER. Test results are descriptive;
hyperparameter runs are selected by validation WER, not by test performance.
These are single-seed experiments. Gains and forgetting are percentage points.

| Run | LR | Status | Best epoch | Val WER (%) | L2 test WER (%) | LS test WER (%) | Target gain (pp) | Forgetting (pp) | Training hours |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| soft_prompt_decoder_p20_lr1e-3_mps | 0.001 | complete | 2 | 10.400 | 13.471 | 3.425 | 1.828 | 0.040 | 2.781 |
| soft_prompt_decoder_p20_lr5e-4_mps | 0.0005 | complete | 2 | 10.434 | 13.958 | 3.425 | 1.340 | 0.040 | 3.029 |
<!-- soft-prompt-results:end -->

## F001 — Full-parameter supervised fine-tuning (Apple M5)

- Status: **Completed and independently verified (2026-11-12).** Run:
  `runs/full_sft_lr1e-5_mps/`; results: `results/full_sft_lr1e-5_mps/`.
- Train all **241,734,912** Whisper-small parameters, encoder and decoder, from
  the original local base (not a previously adapted prompt/LoRA model).
- Same full 9,411 dual training / 1,007 validation utterances and seed 18781 as
  P001/P002. Three epochs, 589 optimizer updates per epoch, 1,767 total.
- FP32 MPS, microbatch 1, accumulation 16, effective batch 16. Non-reentrant
  gradient checkpointing; AdamW with foreach disabled, LR 1e-5, weight decay 0,
  warmup 50, cosine decay to 0.1 LR, gradient clipping 1.0. No SpecAugment;
  training mode with pretrained dropout settings. Transcript/EOS loss only.
- Select lowest full-validation corpus WER after each epoch. Save checksummed
  complete weights + Adam/scheduler/RNG state every 25 updates and around
  validation, with the previous intact snapshot retained. Durable best model
  is separate from the resumable last state. All tensor files stay local.
- Evaluate the selected checkpoint on all 1,011 L2 / 2,620 LibriSpeech test
  utterances with the existing evaluator, FP32 batch 8, English normalization,
  greedy independent transcription and native long-form decoding. Match the
  P001/P002 424-token baseline. Never select checkpoints using test WER.
- Preflight: 18 tests passed (including full encoder/decoder gradients and exact
  optimizer continuation after damaged-snapshot fallback). A real MPS smoke run
  completed two updates, durable saving, full-state reload and small validation.
  The unified evaluator loaded its best checkpoint and decoded both domains.
  Smoke metrics are excluded from formal results.
- Smoke update times were 18.27 / 16.58 seconds (effective batch 16). Sampled MPS
  tensor allocation reached 3,884,590,336 bytes (3.62 GiB), not total unified RAM
  or a true peak. The initial 8–10 hour training estimate was optimistic;
  the formal run required 11.03 training hours, excluding validation and I/O.

Full-validation history (all 1,007 utterances / 8,923 reference words each time):

| Epoch | Update | Validation WER (%) | Selected |
|---|---:|---:|---|
| 1 | 589 | 13.269080 | |
| 2 | 1178 | 13.638911 | |
| 3 | 1767 | 12.484590 | Best full-validation WER |

The selected full model was epoch 3, before either test domain was evaluated.
Its weights SHA-256 is
`d6ed44d86a6e9212320edab5de1e31e22062d64421327a5edf20d9d560ccb732`.
This matches the epoch-3 validation model hash and final evaluation protocol.

| Test domain | Utterances | Reference words | S / D / I | WER (%) | Matched baseline (%) | Change (pp) |
|---|---:|---:|---|---:|---:|---:|
| L2-ARCTIC dual | 1,011 | 9,027 | 1,092 / 97 / 204 | 15.431483 | 15.298549 | Target gain **-0.132935** |
| LibriSpeech test-clean | 2,620 | 53,027 | 2,319 / 308 / 378 | 5.666924 | 3.385068 | Source forgetting **+2.281856** |

Gain is baseline minus adapted target WER; forgetting is adapted minus baseline
source WER. Thus F001 did not improve the target domain and showed substantial
source-domain forgetting under this configuration. Both prompt runs had lower
validation WER (P001: 10.400090%; P002: 10.433711%) and lower target test WER
(13.470699% / 13.958126%), with only +0.039602 pp source forgetting each.
P001 remains the prompt choice by validation WER. These single-seed results
describe the tested settings; they do not establish that full SFT always loses
to soft prompts. No additional hyperparameter runs were performed.

| Recorded phase | Seconds | Hours |
|---|---:|---:|
| Training updates | 39,691.37 | 11.0254 |
| Three complete validation passes | 996.84 | 0.2769 |
| Checkpoint publication | 322.68 | 0.0896 |
| Final L2 test evaluation | 308.42 | 0.0857 |
| Final LibriSpeech test evaluation | 983.42 | 0.2732 |

The uninterrupted formal session ran from 2026-11-12 03:51:39 UTC to
15:36:55 UTC, about 11 h 45 min including evaluation and orchestration.
Phase counters measure their respective code regions, so their sum is not an
exact wall-time measurement. The existing matched baseline predictions were
resumed from cache, with no additional baseline inference. Its incidental load
time/timestamp rewrite was excluded from this results commit.

The 16 GB M5 Air completed all 1,767 updates without an out-of-memory error.
Maximum sampled MPS tensor allocation was 3,887,867,136 bytes (3.62 GiB).
This is neither a true allocation peak nor total process/unified RAM; it omits
CPU allocations, driver/cache memory and allocations between sampling points.
The selected weight file is 966,995,080 bytes; optimizer/RNG state and retained
backup snapshots require additional disk space. Full weights and resumable
snapshots remain local. Training time was roughly 4.0 times P001 and 3.6 times
P002 on the same device, with different microbatch/checkpointing settings.

Independent verification recomputed every normalized per-utterance JiWER
alignment and corpus S/D/I count, checked complete unique IDs, references,
audio paths and audio-header durations, and verified all nine LibriSpeech
recordings longer than 30 seconds. All validation and test outputs had zero
generation-limit warnings. The log contains only the benign Transformers
save-time warning that moves generation fields from model config to generation
config; no failed generation or traceback occurred. Base/tokenizer, train/val/
test manifest and selected checkpoint hashes were checked against the saved
protocol; baseline and F001 decoding settings match. See
`results/full_sft_lr1e-5_mps/independent_verification.json` for audit counts and
hashes. All 18 evaluator, prompt and full-SFT unit tests passed after completion.

```bash
.venv/bin/python -u scripts/train_full.py \
  --out-dir runs/full_sft_lr1e-5_mps --device mps \
  --lr 1e-5 --epochs 3 --batch-size 1 --grad-accum 16 \
  --eval-batch-size 8 --warmup-steps 50 --save-every 25
```

Resume with `--resume-run runs/full_sft_lr1e-5_mps --device mps`.
