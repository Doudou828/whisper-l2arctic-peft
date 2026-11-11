# Experiment log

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
