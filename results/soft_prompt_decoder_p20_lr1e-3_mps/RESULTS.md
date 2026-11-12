# soft_prompt_decoder_p20_lr1e-3_mps results

- Status: complete
- Started at (UTC): 2026-11-11T23:09:11.612728+00:00
- Model: `/Users/vincentshuaweibookair/CMU/18781/whisper-l2arctic-peft/models/whisper-small`
- Adaptation: shallow decoder-input soft prompt; 20 learned vectors after SOT, before the language/task controls; frozen backbone.
- Soft prompt checkpoint: `/Users/vincentshuaweibookair/CMU/18781/whisper-l2arctic-peft/runs/soft_prompt_decoder_p20_lr1e-3_mps/checkpoints/best/step-000000001178-1794431042558223000` (hashes recorded in summary.json).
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
| l2_test_dual | target | 1011 | 1.024 | 9027 | 975 | 80 | 161 | 13.471 | 6.30 | 0.102 |
| libri_test_clean | source | 2620 | 5.403 | 53027 | 1378 | 223 | 215 | 3.425 | 23.76 | 0.073 |

Evaluation time includes audio loading, resampling, feature extraction, and generation; model loading is excluded. RTF = evaluation seconds / audio seconds.

## l2_test_dual: results by accent

| Accent | Utterances | Reference words | WER (%) |
|---|---:|---:|---:|
| Arabic | 151 | 1336 | 20.958 |
| Hindi | 172 | 1539 | 5.198 |
| Korean | 172 | 1539 | 7.083 |
| Mandarin | 172 | 1535 | 15.505 |
| Spanish | 172 | 1539 | 9.422 |
| Vietnamese | 172 | 1539 | 23.652 |

## Comparison with the original model

```json
{
  "l2_test_dual": {
    "baseline_wer_percent": 15.298548798050293,
    "current_wer_percent": 13.470699014068904,
    "target_gain_pp": 1.8278497839813888
  },
  "libri_test_clean": {
    "baseline_wer_percent": 3.3850679842344467,
    "current_wer_percent": 3.4246704509023704,
    "source_forgetting_pp": 0.039602466667923775
  }
}
```

## Reproducibility and provenance

- `summary.json`: full configuration, model and manifest SHA-256 hashes, dependency versions, metrics, and runtime.
- `*.predictions.jsonl`: per-utterance raw and normalized transcripts with S/D/I error counts.
- `*.metrics.json`: overall WER and breakdowns by speaker and accent.
- Use validation sets for data and hyperparameter decisions; keep the evaluation protocol consistent between baseline and adapted models.
- Memory figures, if recorded, describe inference allocations only. MPS values are sampled after batches and are not peak training memory.
