# Dataset Partitioning & Distribution Specification (Seed: 18781)

**Course Project**: CMU 18-781 — Parameter-Efficient Adaptation of Whisper to Accented Speech with Continual Learning Methods Against Forgetting  
**Target Corpus**: L2-ARCTIC Speech Corpus (v5.0)  
**Source Corpus**: LibriSpeech ASR Corpus  
**Fixed Random Seed**: `18781` (CMU course identifier for strict reproducibility across all team members)  
**Audit Status**: Verified on disk (33,190 audio files, 0 missing, 0 empty transcripts)

---

## 1. Full-Corpus Summary (Speaker-Only Splits and Source Subsets)

The L2-ARCTIC counts in this section describe the full speaker-only manifests. The primary adaptation experiments use the smaller **dual-disjoint** manifests in Section 3.

| Domain | Split Name | Role / Purpose | Speakers | Utterances | Audio Duration | Sample Rate | Audio Format | Manifest File |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Target (L2-ARCTIC)** | `train` | Adaptation Training (50%) | 12 (6M, 6F) | **13,451** | **13.33 h** (47,991.1 s) | 44.1 kHz | WAV | `data/manifest_train.jsonl` |
| **Target (L2-ARCTIC)** | `val` | Accent Validation & Tuning | 6 (3M, 3F) | **6,786** | **7.05 h** (25,364.5 s) | 44.1 kHz | WAV | `data/manifest_val.jsonl` |
| **Target (L2-ARCTIC)** | `test` | Unseen Speaker Evaluation | 6 (3M, 3F) | **6,630** | **6.70 h** (24,109.9 s) | 44.1 kHz | WAV | `data/manifest_test.jsonl` |
| **Source (LibriSpeech)**| `replay_1000` | Continual Replay Buffer | Multi | **1,000** | **3.61 h** (12,999.7 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_replay_1000.jsonl` |
| **Source (LibriSpeech)**| `dev-clean` | Pareto Trade-off Tuning | 40 | **2,703** | **5.39 h** (19,396.1 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_dev_clean.jsonl` |
| **Source (LibriSpeech)**| `test-clean` | Catastrophic Forgetting Test | 40 | **2,620** | **5.40 h** (19,452.5 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_test_clean.jsonl` |
| **Grand Total** | — | **Full Project Corpora** | — | **33,190** | **41.48 h** (149,313.8 s) | — | — | **6 Manifests in `data/`** |

---

## 2. Partitioning Rationale & Methodology

### 2.1 Dual-Disjoint Splitting (Speaker- AND Sentence-Disjoint)
In Automatic Speech Recognition (ASR) accent adaptation, splitting utterances randomly across splits (`train_test_split`) causes severe **speaker memorization**. Furthermore, because CMU ARCTIC / L2-ARCTIC uses a fixed prompt set of 1,132 phonetically balanced sentences, evaluating unseen speakers on **the same prompt sentences** can introduce **language model (LM) prompt memorization** into the decoder.

To prevent speaker and prompt overlap between adaptation splits, our primary experimental protocol enforces **Dual-Disjoint Partitioning**. This does not establish whether any recording or transcript was present in Whisper pretraining:
1. **Speaker-Disjoint**:
   $$\text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{val}} = \emptyset, \quad \text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{test}} = \emptyset, \quad \text{Speakers}_{\text{val}} \cap \text{Speakers}_{\text{test}} = \emptyset$$
2. **Sentence/Prompt-Disjoint**:
   $$\text{Prompts}_{\text{train}} \cap \text{Prompts}_{\text{val}} = \emptyset, \quad \text{Prompts}_{\text{train}} \cap \text{Prompts}_{\text{test}} = \emptyset, \quad \text{Prompts}_{\text{val}} \cap \text{Prompts}_{\text{test}} = \emptyset$$

### 2.2 Rationale for a 70% : 15% : 15% Prompt Split
Rather than an 80:10:10 split (where a 10% test set contains only ~670 utterances, or ~110 utterances / 6 minutes per accent), we adopt **70% : 15% : 15%**:
* **Evaluation Budget**: With 70:15:15, `test_dual` has **1,011 utterances (1.02 hours)**, giving approximately 170 sentences per accent. This is a practical allocation, not a universal statistical threshold or a proof of an optimal split.
* **Training Budget**: 70% of prompts yields **9,411 training utterances (9.35 hours)** across 12 speakers. Convergence and overfitting must be assessed on the validation split.
* **Set A / Set B Stratification**: The script partitions the 593 Set A and 539 Set B prompts separately, preserving their approximate proportions in each split. This does not by itself guarantee phonetic balance of the resulting subsets:
  - **Train Prompts**: 792 prompts (415 from Set A, 377 from Set B)
  - **Val Prompts**: 168 prompts (88 from Set A, 80 from Set B)
  - **Test Prompts**: 172 prompts (90 from Set A, 82 from Set B)

### 2.3 Acoustic vs. LM Generalization Ablation (Seen vs. Unseen Prompts)
To examine the effect of prompt familiarity, we provide two parallel test sets for the 6 held-out test speakers. These contain different sentences, so differences in linguistic difficulty may also affect WER:
1. **`manifest_test_dual.jsonl` (Unseen Speakers + Unseen Prompts, 1,011 utts, 1.02 h)**: The primary evaluation benchmark.
2. **`manifest_test_seen_prompts.jsonl` (Unseen Speakers + Seen Prompts, 4,641 utts, 4.70 h)**: Evaluates whether prompt familiarity alters WER gains on unseen voices.

---

## 3. Dual-Disjoint Dataset Manifests (Recommended Protocol)

| Split File | Role | Speakers | Prompts Included | Utterances | Audio Duration |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`manifest_train_dual.jsonl`** | Training (PEFT / Full-FT) | 12 (6M, 6F) | 792 Train Prompts | **9,411** | **9.35 h** |
| **`manifest_val_dual.jsonl`** | Validation & Early Stopping | 6 (3M, 3F) | 168 Val Prompts | **1,007** | **1.02 h** |
| **`manifest_test_dual.jsonl`** | **Primary Benchmark (Strict)** | 6 (3M, 3F) | 172 Test Prompts | **1,011** | **1.02 h** |
| **`manifest_test_seen_prompts.jsonl`** | Prompt Ablation Control | 6 (3M, 3F) | 792 Train Prompts | **4,641** | **4.70 h** |

*(Note: The full-speaker manifests `manifest_train.jsonl`, `manifest_val.jsonl`, `manifest_test.jsonl` are also preserved in `data/` for optional speaker-only disjoint comparisons).*

---

## 4. Full Speaker-Only Statistics (L2-ARCTIC Target Domain)

The following counts describe full speaker-only manifests, not the smaller dual-disjoint subsets. Speaker assignments are shared between the two protocols. All six accents occur in training, validation, and test; evaluation holds out speakers rather than entire accents.

### Table 1: Overall Partition Summary

| Split | Speakers | Gender Ratio (M : F) | Utterance Count | Utterance % | Audio Duration (Hours) | Audio Duration (Seconds) | Duration % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 12 | 6 M : 6 F | **13,451** | 50.07% | **13.33 h** | 47,991.1 s | 49.24% |
| **Validation** | 6 | 3 M : 3 F | **6,786** | 25.26% | **7.05 h** | 25,364.5 s | 26.02% |
| **Test** | 6 | 3 M : 3 F | **6,630** | 24.68% | **6.70 h** | 24,109.9 s | 24.74% |
| **Total Corpus** | **24** | **12 M : 12 F** | **26,867** | **100.00%** | **27.07 h** | **97,465.5 s** | **100.00%** |

*Note: In the Test set, speaker `SKA` read 974 sentences (rather than ~1130), resulting in 6,630 utterances for Test compared to 6,786 for Val.*

---

### Table 2: Detailed Speaker Assignment by Accent (Seed: 18781)

| Accent | Train Speakers (1M + 1F) | Val Speaker (1 spk) | Test Speaker (1 spk) | Train Utterances (Hours) | Val Utterances (Hours) | Test Utterances (Hours) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Arabic** | **YBAA** (M), **ZHAA** (F) | **ABA** (M) | **SKA** (F) | 2,262 utts (2.26 h) | 1,129 utts (1.26 h) | 974 utts (0.86 h) |
| **Chinese (Mandarin)** | **TXHC** (M), **LXC** (F) | **NCC** (F) | **BWC** (M) | 2,263 utts (2.35 h) | 1,131 utts (1.16 h) | 1,130 utts (1.28 h) |
| **Hindi** | **RRBI** (M), **SVBI** (F) | **TNI** (F) | **ASI** (M) | 2,262 utts (1.94 h) | 1,131 utts (0.99 h) | 1,131 utts (0.93 h) |
| **Korean** | **HKK** (M), **YDCK** (F) | **YKWK** (M) | **HJK** (F) | 2,262 utts (2.46 h) | 1,131 utts (1.13 h) | 1,131 utts (0.96 h) |
| **Spanish** | **EBVS** (M), **NJS** (F) | **ERMS** (M) | **MBMPS** (F) | 2,138 utts (2.04 h) | 1,132 utts (1.29 h) | 1,132 utts (1.36 h) |
| **Vietnamese** | **HQTV** (M), **THV** (F) | **PNV** (F) | **TLV** (M) | 2,264 utts (2.28 h) | 1,132 utts (1.21 h) | 1,132 utts (1.30 h) |
| **Total** | **12 Speakers** | **6 Speakers** | **6 Speakers** | **13,451 utts (13.33 h)** | **6,786 utts (7.05 h)** | **6,630 utts (6.70 h)** |

---

### Table 3: Complete Per-Speaker Audited Metrics

| Speaker ID | Accent | Gender | Split Assignment | Matched Utterances | Audio Duration (Minutes) | Audio Duration (Seconds) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ABA** | Arabic | M | **Val** | 1,129 | 75.77 min | 4,546.0 s |
| **ASI** | Hindi | M | **Test** | 1,131 | 55.65 min | 3,338.8 s |
| **BWC** | Mandarin | M | **Test** | 1,130 | 76.86 min | 4,611.8 s |
| **EBVS** | Spanish | M | **Train** | 1,007 | 63.13 min | 3,788.1 s |
| **ERMS** | Spanish | M | **Val** | 1,132 | 77.22 min | 4,633.2 s |
| **HJK** | Korean | F | **Test** | 1,131 | 57.53 min | 3,452.1 s |
| **HKK** | Korean | M | **Train** | 1,131 | 69.74 min | 4,184.7 s |
| **HQTV** | Vietnamese | M | **Train** | 1,132 | 68.98 min | 4,138.9 s |
| **LXC** | Mandarin | F | **Train** | 1,131 | 75.49 min | 4,529.5 s |
| **MBMPS** | Spanish | F | **Test** | 1,132 | 81.75 min | 4,904.8 s |
| **NCC** | Mandarin | F | **Val** | 1,131 | 69.58 min | 4,174.9 s |
| **NJS** | Spanish | F | **Train** | 1,131 | 59.32 min | 3,559.4 s |
| **PNV** | Vietnamese | F | **Val** | 1,132 | 72.88 min | 4,372.9 s |
| **RRBI** | Hindi | M | **Train** | 1,130 | 64.78 min | 3,887.1 s |
| **SKA** | Arabic | F | **Test** | 974 | 51.81 min | 3,108.8 s |
| **SVBI** | Hindi | F | **Train** | 1,132 | 51.75 min | 3,105.1 s |
| **THV** | Vietnamese | F | **Train** | 1,132 | 67.93 min | 4,075.7 s |
| **TLV** | Vietnamese | M | **Test** | 1,132 | 78.23 min | 4,693.8 s |
| **TNI** | Hindi | F | **Val** | 1,131 | 59.62 min | 3,577.0 s |
| **TXHC** | Mandarin | M | **Train** | 1,132 | 65.31 min | 3,918.4 s |
| **YBAA** | Arabic | M | **Train** | 1,130 | 72.22 min | 4,333.1 s |
| **YDCK** | Korean | F | **Train** | 1,131 | 77.88 min | 4,672.6 s |
| **YKWK** | Korean | M | **Val** | 1,131 | 67.68 min | 4,060.5 s |
| **ZHAA** | Arabic | F | **Train** | 1,132 | 63.31 min | 3,798.8 s |

---

## 5. Source Domain (LibriSpeech) Automation & Statistics

To measure and mitigate **Catastrophic Forgetting** on general native English:

1. **Source Evaluation Set (Forgetting Metric)**:
   - **`test-clean`**: 2,620 utterances (5.40 hours, 40 speakers).
   - Degradation metric: $\text{Degradation} = \text{WER}_{\text{adapted}}^{\text{test-clean}} - \text{WER}_{\text{base}}^{\text{test-clean}}$.
2. **Source Validation Set (Pareto Hyperparameter Tuning)**:
   - **`dev-clean`**: 2,703 utterances (5.39 hours, 40 speakers).
   - Used to select continual learning hyperparameters (Weight Averaging $\lambda$, Continual SSVD rank $k$) without test-set leakage.
3. **Experience Replay Buffer**:
   - Streamed from **`train-clean-100`** with fixed `seed=18781`.
   - Size: **1,000 utterances** (3.61 hours).
   - Batch Training Mixing Ratio: **90% L2-ARCTIC Target + 10% LibriSpeech Replay Buffer**.

### LibriSpeech Preparation Command (Hugging Face Automated)
Teammates can fetch all three subsets (saving lossless 16kHz audio locally to prevent training timeouts) with a single command:
```bash
# 1. Install prerequisites
pip install datasets soundfile

# 2. Run automated fetcher (downloads replay 1000 utts, test-clean, dev-clean)
python3 prepare_librispeech.py
```
*(Optional flags: `--subsets replay` to only pull the 1000-utterance replay buffer; `--replay-samples 500` to adjust buffer size).*

---

## 6. Directory Structure & Relative Path Portability

All manifests in `data/` use **relative paths** starting from the project root directory. The project workspace is laid out as follows:

```text
whisper-l2arctic-peft/
├── data/
│   ├── manifest_train_dual.jsonl                 #  9,411 lines (Dual Train: 12 spk x 792 prompts, 9.35 hrs)
│   ├── manifest_val_dual.jsonl                   #  1,007 lines (Dual Val: 6 spk x 168 prompts, 1.02 hrs)
│   ├── manifest_test_dual.jsonl                  #  1,011 lines (Dual Test: Strict Unseen Spk & Prompt, 1.02 hrs)
│   ├── manifest_test_seen_prompts.jsonl          #  4,641 lines (Prompt Ablation: 6 spk x 792 prompts, 4.70 hrs)
│   ├── manifest_train.jsonl                      # 13,451 lines (Speaker-Only Disjoint Train, 13.33 hrs)
│   ├── manifest_val.jsonl                        #  6,786 lines (Speaker-Only Disjoint Val, 7.05 hrs)
│   ├── manifest_test.jsonl                       #  6,630 lines (Speaker-Only Disjoint Test, 6.70 hrs)
│   ├── manifest_librispeech_replay_1000.jsonl    #  1,000 lines (LibriSpeech Replay)
│   ├── manifest_librispeech_dev_clean.jsonl      #  2,703 lines (LibriSpeech Val)
│   ├── manifest_librispeech_test_clean.jsonl     #  2,620 lines (LibriSpeech Test)
│   ├── dual_disjoint_summary.json                # Dual-Disjoint metadata summary
│   └── split_summary.json
├── l2arctic_release_v5.0/                        # 24 Speaker folders (44.1kHz WAV)
├── librispeech/                                  # 16kHz FLAC audio
├── split_l2arctic_dual.py                        # Script to generate Dual-Disjoint manifests
├── split_l2arctic.py                             # Script to generate Speaker-Only manifests
├── prepare_librispeech.py                        # Script to stream & prepare LibriSpeech
└── DATA_SPLIT_README.md                          # This documentation
```

---

## 7. DataLoader & Audio Preprocessing for Whisper

### 7.1 Audio Resampling (Crucial: 44.1 kHz vs 16.0 kHz)
* **L2-ARCTIC**: Audio is recorded at **44.1 kHz**.
* **LibriSpeech**: Audio is pre-saved at **16.0 kHz**.
* **Whisper Input Requirement**: Whisper strictly accepts **16.0 kHz single-channel audio**. Always check and resample when loading:

```python
import torchaudio
import torch

def load_audio(audio_path, target_sr=16000):
    waveform, sr = torchaudio.load(audio_path)
    # Convert multi-channel to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    # Resample if not 16kHz
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)
    return waveform.squeeze(0)  # Shape: [T]
```

### 7.2 ASR Normalization Rule (WER Computation)
Whisper generates mixed-case text with punctuation, whereas L2-ARCTIC ground-truth transcripts contain upper/lower case text with minimal punctuation.  
**Always apply the official normalizer before WER computation**:
```python
from transformers import WhisperTokenizer
tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small")
normalizer = tokenizer.normalize  # Whisper EnglishTextNormalizer

clean_ref = normalizer(reference_text)
clean_hyp = normalizer(hypothesis_text)
```

Both current evaluators use EnglishTextNormalizer. The older BasicTextNormalizer protocol produces different WER values and must not be mixed with these results.
