# Whisper-small matched baseline (424 tokens) results

- Status: complete
- Started at (UTC): 2026-11-11T22:37:17.439964+00:00
- Model: `/Users/vincentshuaweibookair/CMU/18781/whisper-l2arctic-peft/models/whisper-small`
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
| l2_test_dual | target | 1011 | 1.024 | 9027 | 1125 | 87 | 169 | 15.299 | 6.51 | 0.106 |
| libri_test_clean | source | 2620 | 5.403 | 53027 | 1296 | 297 | 202 | 3.385 | 25.30 | 0.078 |

Evaluation time includes audio loading, resampling, feature extraction, and generation; model loading is excluded. RTF = evaluation seconds / audio seconds.

## l2_test_dual: results by accent

| Accent | Utterances | Reference words | WER (%) |
|---|---:|---:|---:|
| Arabic | 151 | 1336 | 22.829 |
| Hindi | 172 | 1539 | 6.888 |
| Korean | 172 | 1539 | 6.888 |
| Mandarin | 172 | 1535 | 18.371 |
| Spanish | 172 | 1539 | 9.032 |
| Vietnamese | 172 | 1539 | 28.785 |

No baseline comparison was supplied. For an unadapted baseline, target gain and source forgetting can only be calculated after evaluating an adapted model under the same protocol.

## Reproducibility and provenance

- `summary.json`: full configuration, model and manifest SHA-256 hashes, dependency versions, metrics, and runtime.
- `*.predictions.jsonl`: per-utterance raw and normalized transcripts with S/D/I error counts.
- `*.metrics.json`: overall WER and breakdowns by speaker and accent.
- Use validation sets for data and hyperparameter decisions; keep the evaluation protocol consistent between baseline and adapted models.
- Memory figures, if recorded, describe inference allocations only. MPS values are sampled after batches and are not peak training memory.
