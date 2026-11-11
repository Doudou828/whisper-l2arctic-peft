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
| `scripts/eval_whisper.py` | Evaluate whisper-small (optionally + PEFT adapter) on named sets |
| `scripts/train_lora.py` | LoRA training (encoder / decoder / both), SpecAugment, early stopping on L2 val WER, source-domain monitoring |
| `scripts/resample_l2arctic.py` | One-off 44.1 kHz → 16 kHz conversion of L2-ARCTIC |
| `scripts/colab_restore.sh` | Restore data + previous results on a fresh Colab runtime from Google Drive |
| `results/<run>/` | `summary.json` (WER, CI, per-accent) and per-utterance hypotheses |
| `runs/<run>/` | Training config, log and summary (adapter weights are on Drive, not in git) |

Datasets and adapter weights are not in the repository.

## Evaluation protocol

- Decoding: greedy, `language=en`, `task=transcribe`; utterances > 30 s use Whisper long-form decoding.
- Text normalization: Whisper `EnglishTextNormalizer` for both reference and hypothesis.
- Metric: corpus WER with utterance-level bootstrap 95% CI (1000 resamples, seed 18781).
- Target gain = WER_base(L2) − WER_adapted(L2); forgetting = WER_adapted(LS) − WER_base(LS).
- Model selection uses `l2_val` only; `l2_test` / `ls_test` are evaluated once for final models.

## Usage

```bash
# baseline
python3 scripts/eval_whisper.py --sets l2_val l2_test ls_dev ls_test --out_dir results/baseline_whisper-small

# LoRA (encoder-only, SpecAugment)
python3 scripts/train_lora.py --out_dir runs/lora_enc_r32_lr5e-5_sa --lora_scope encoder --spec_augment \
    --rank 32 --alpha 64 --lr 5e-5
python3 scripts/eval_whisper.py --adapter runs/lora_enc_r32_lr5e-5_sa/best --sets l2_val ls_dev \
    --batch_size 64 --out_dir results/lora_enc_r32_lr5e-5_sa
```

Environment: Colab Pro, NVIDIA L4, torch 2.14, transformers 5.22, peft 0.21.

## Results so far (WER %, dev sets)

| Run | Trainable | L2 val | LS dev |
|---|---|---|---|
| whisper-small baseline | – | 11.35 | 3.42 |
| LoRA enc+dec, r32, lr 5e-4 | 5.09% | 11.35 (best = step 0, overfits) | 3.42 |
| LoRA enc, r32, lr 5e-4, SA | 2.15% | 10.64 | 4.40 |
| LoRA enc, r32, lr 2e-4, SA | 2.15% | 10.29 | 4.25 |
| LoRA enc, r32, lr 1e-4, SA | 2.15% | 9.93 | 4.30 |
| LoRA enc, r32, lr 5e-5, SA | 2.15% | **9.82** | **3.72** |

Baseline test: L2 test 15.33, LS test 3.39.
