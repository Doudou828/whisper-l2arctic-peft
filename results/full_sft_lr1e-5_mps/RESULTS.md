# full_sft_lr1e-5_mps results

- Status: complete
- Started at (UTC): 2026-11-12T15:15:22.042058+00:00
- Model: `/Users/vincentshuaweibookair/CMU/18781/whisper-l2arctic-peft/models/whisper-small`
- Adaptation: full-parameter supervised fine-tuning; encoder and decoder updated.
- Full checkpoint: `/Users/vincentshuaweibookair/CMU/18781/whisper-l2arctic-peft/runs/full_sft_lr1e-5_mps/checkpoints/best/step-000000001767-1794496510155046000` (hashes recorded in summary.json).
- Device: mps; macOS-26.6.2-arm64-arm-64bit-Mach-O
- Precision: float32; batch size: 8
- Text normalization: english, applied to both references and hypotheses.
- Decoding: English transcription; no sampling; beams=1; max_new_tokens=424.
- Audio: mono, resampled to 16 kHz; recordings longer than 30 seconds are decoded individually in full using native timestamp-based long-form decoding. Special tokens are removed from the decoded text.
- No reference transcripts, ARCTIC PROMPTS, or text from other recordings are supplied as decoding prompts.
- WER = 100 × (substitutions + deletions + insertions) / reference words; counts are pooled across the corpus, rather than averaging utterance WERs.
- Sample scope: complete manifests.

| Dataset | Domain | Utterances | Audio hours | Reference words | S | D | I | WER (%) | Evaluation minutes | RTF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| l2_test_dual | target | 1011 | 1.024 | 9027 | 1092 | 97 | 204 | 15.431 | 5.14 | 0.084 |
| libri_test_clean | source | 2620 | 5.403 | 53027 | 2319 | 308 | 378 | 5.667 | 16.39 | 0.051 |

Evaluation time includes audio loading, resampling, feature extraction, and generation; model loading is excluded. RTF = evaluation seconds / audio seconds.

## l2_test_dual: results by accent

| Accent | Utterances | Reference words | WER (%) |
|---|---:|---:|---:|
| Arabic | 151 | 1336 | 19.536 |
| Hindi | 172 | 1539 | 8.382 |
| Korean | 172 | 1539 | 10.331 |
| Mandarin | 172 | 1535 | 19.349 |
| Spanish | 172 | 1539 | 11.826 |
| Vietnamese | 172 | 1539 | 23.717 |

## Comparison with the original model

```json
{
  "l2_test_dual": {
    "baseline_wer_percent": 15.298548798050293,
    "current_wer_percent": 15.431483327794394,
    "target_gain_pp": -0.13293452974410158
  },
  "libri_test_clean": {
    "baseline_wer_percent": 3.3850679842344467,
    "current_wer_percent": 5.6669243970053,
    "source_forgetting_pp": 2.281856412770853
  }
}
```

## Reproducibility and provenance

- `summary.json`: full configuration, model and manifest SHA-256 hashes, dependency versions, metrics, and runtime.
- `*.predictions.jsonl`: per-utterance raw and normalized transcripts with S/D/I error counts.
- `*.metrics.json`: overall WER and breakdowns by speaker and accent.
- Use validation sets for data and hyperparameter decisions; keep the evaluation protocol consistent between baseline and adapted models.
- Memory figures, if recorded, describe inference allocations only. MPS values are sampled after batches and are not peak training memory.
