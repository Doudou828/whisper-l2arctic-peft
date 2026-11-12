# Parameter-efficient adaptation of Whisper to non-native English

CMU 18-781 group project. We adapt `openai/whisper-small` to accented English
(L2-ARCTIC) with full fine-tuning, LoRA, adapters and prompt tuning under equal data,
and measure the WER gain on the target domain against the WER degradation (forgetting)
on LibriSpeech. Later stages study forgetting mitigations (replay, weight averaging,
EWC, distillation, ...), data-amount scaling and sequential adaptation.

## Repository layout

| Path | Contents |
|---|---|
| `split_l2arctic.py`, `prepare_librispeech.py` | Speaker-disjoint L2-ARCTIC split and LibriSpeech subsets (see `DATA_SPLIT_README.md`) |
| `split_l2arctic_dual.py` | Speaker- **and** sentence-disjoint split used for all experiments (train 9,411 / val 1,007 / test 1,011 utts) |
| `scripts/asr_common.py` | Named eval/train sets, audio loading, Whisper EnglishTextNormalizer, WER with S/D/I and bootstrap CI |
| `scripts/eval_whisper.py` | Single resumable CUDA/MPS/CPU evaluator; local/Hub models, optional mergeable PEFT adapter, English reports |
| `scripts/train_lora.py` | LoRA training (encoder / decoder / both), SpecAugment, early stopping on L2 val WER, source-domain monitoring |
| `scripts/resample_l2arctic.py` | One-off 44.1 kHz → 16 kHz conversion of L2-ARCTIC |
| `scripts/colab_restore.sh` | Restore data + previous results on a fresh Colab runtime from Google Drive |
| `test_eval_whisper.py` | Verification tests for the unified evaluator |
| `EXPERIMENTS.md`, `EVALUATION_README.md` | English experiment log, Apple M5 baseline reproduction, and offline evaluation instructions |
| `requirements-eval.txt`, `requirements-eval-lock.txt` | Offline evaluator dependencies and installed B001 package versions |
| `results/<run>/` | WER, per-accent results, provenance, and per-utterance hypotheses; legacy and current schemas are documented in `EVALUATION_README.md` |
| `runs/<run>/` | Training config, log and summary (adapter weights are on Drive, not in git) |

Datasets and adapter weights are not in the repository.

There is one evaluation entry point: `scripts/eval_whisper.py`. The former local
`evaluate_whisper.py` has been consolidated into it. The two L2-ARCTIC split
scripts are successive preparation stages, not duplicate implementations:
`split_l2arctic.py` builds the speaker-disjoint manifests, then
`split_l2arctic_dual.py` filters them into speaker-and-prompt-disjoint manifests.
`scripts/resample_l2arctic.py` is optional offline audio preprocessing; evaluation
and training also resample during loading when needed.

## Evaluation protocol

- Decoding: greedy, `language=en`, `task=transcribe`; utterances > 30 s use Whisper long-form decoding.
- Text normalization: Whisper `EnglishTextNormalizer` for both reference and hypothesis.
- Metric: corpus WER with utterance-level bootstrap 95% CI (1000 resamples, seed 18781).
- Target gain = WER_base(L2) − WER_adapted(L2); forgetting = WER_adapted(LS) − WER_base(LS).
- Model selection uses `l2_val` only; `l2_test` / `ls_test` are evaluated once for final models.

## Usage

```bash
# baseline
python3 scripts/eval_whisper.py --sets l2_val l2_test ls_dev ls_test --out_dir results/baseline_unified

# LoRA (encoder-only, SpecAugment)
python3 scripts/train_lora.py --out_dir runs/lora_enc_r32_lr5e-5_sa --lora_scope encoder --spec_augment \
    --rank 32 --alpha 64 --lr 5e-5
python3 scripts/eval_whisper.py --adapter runs/lora_enc_r32_lr5e-5_sa/best --sets l2_val ls_dev \
    --batch_size 64 --out_dir results/lora_enc_r32_lr5e-5_sa_eval
```

Historical training environment: Colab Pro, NVIDIA L4, torch 2.14, transformers 5.22, peft 0.21. Training remains CUDA-oriented. For local evaluation dependencies, install `requirements-eval.txt`; install a compatible `peft` package additionally when loading unmerged adapters.

## Results so far (WER %, dev sets)

| Run | Trainable | L2 val | LS dev |
|---|---|---|---|
| whisper-small baseline | – | 11.35 | 3.42 |
| LoRA enc+dec, r32, lr 5e-4 | 5.09% | 11.35 (best = step 0, overfits) | 3.42 |
| LoRA enc, r32, lr 5e-4, SA | 2.15% | 10.64 | 4.40 |
| LoRA enc, r32, lr 2e-4, SA | 2.15% | 10.29 | 4.25 |
| LoRA enc, r32, lr 1e-4, SA | 2.15% | 9.93 | 4.30 |
| LoRA enc, r32, lr 5e-5, SA | 2.15% | 9.82 | 3.72 |
| LoRA enc, r32, lr 2e-5, SA | 2.15% | **9.63** | 3.66 |
| LoRA enc, r8, lr 2e-5, SA | 0.55% | 9.81 | **3.48** |
| LoRA enc, r64, lr 2e-5, SA | 4.21% | 9.94 | 3.70 |

## Final LoRA test results (WER %, 95% bootstrap CI, NVIDIA L4)

Model selection on `l2_val` only; each model evaluated once on the test sets. Gain and
forgetting are relative to the L4 baseline in `results/baseline_whisper-small/`.

| Model | Trainable | L2 test | Δ (gain) | LS test | Δ (forgetting) |
|---|---|---|---|---|---|
| whisper-small baseline | – | 15.33 [14.24, 16.47] | – | 3.39 [3.14, 3.64] | – |
| LoRA enc r32 lr 2e-5 SA (selected) | 2.15% | **12.81** [11.77, 13.84] | −2.52 | 3.52 [3.30, 3.78] | +0.13 |
| LoRA enc r8 lr 2e-5 SA | 0.55% | 13.03 [11.95, 14.09] | −2.30 | **3.37** [3.16, 3.60] | −0.02 |

Per-accent L2 test WER (baseline → LoRA r32): Arabic 22.83 → 18.64, Hindi 6.82 → 5.78,
Korean 6.82 → 6.56, Mandarin 18.50 → 15.24, Spanish 9.03 → 9.29, Vietnamese 28.98 → 22.09.

LoRA results above were produced with the earlier (pre-unification) `eval_whisper.py`
on Colab; they use the same protocol (greedy, EnglishTextNormalizer, corpus WER) and
the legacy `summary.json` / `*.hyp.jsonl` schema described in `EVALUATION_README.md`.

## Independent Apple M5 baseline reproduction

An additional unadapted Whisper-small run on Apple M5 (MPS, FP32, batch size 8)
obtained **15.299%** L2 dual test WER and **3.385%** LibriSpeech test-clean WER.
Its outputs are in `results/baseline_whisper-small_mps_fp32/`, separate from
the existing L4 baseline in `results/baseline_whisper-small/`.
See [EXPERIMENTS.md](EXPERIMENTS.md) for exact counts, settings, limitations,
and the relationship between the two runs. The small differences are not averaged;
existing LoRA comparisons retain the GPU baseline. Use one consistent evaluation
protocol for the final comparison across adaptation methods.

All new evaluations use the same `scripts/eval_whisper.py` entry point. For local inference and resumption on CUDA, Apple Silicon, or CPU, follow
[EVALUATION_README.md](EVALUATION_README.md). These evaluator requirements are
separate from the Colab training environment above.

## Local development

Work from the cloned repository root (`whisper-l2arctic-peft/` on this Mac). The local `data/`, `l2arctic_release_v5.0/`, `librispeech/`, `models/`, and `.venv/` directories are already available there and are ignored by Git. They are not uploaded with code or results. Activate the migrated environment with `source .venv/bin/activate`.

`.gitignore` also excludes alternative dataset directories, audio files, dataset
archives, Arrow/Parquet files, feature arrays, model weights, checkpoints, caches,
and smoke-test outputs. Deliberate experiment summaries, predictions, and training
configurations remain tracked. Generated manifests under `data/` are local;
teammates regenerate them using the preparation scripts and fixed seed.

```bash
python -m unittest -v test_eval_whisper.py
python scripts/eval_whisper.py --sets l2_test ls_test --max_samples 2 \
  --out_dir results/smoke_local
```

Use a new result directory for each experiment. Historical result directories are kept for provenance.
