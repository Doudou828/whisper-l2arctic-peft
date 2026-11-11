# Dataset Partitioning & Distribution Specification (Seed: 18781)

**Course Project**: CMU 18-781 — Parameter-Efficient Adaptation of Whisper to Accented Speech with Continual Learning Methods Against Forgetting  
**Target Corpus**: L2-ARCTIC Speech Corpus (v5.0)  
**Source Corpus**: LibriSpeech ASR Corpus  
**Fixed Random Seed**: `18781` (CMU course identifier for strict reproducibility across all team members)  
**Audit Status**: Verified on disk (33,190 audio files, 0 missing, 0 empty transcripts)

---

## 1. Master Dataset Summary (All 6 Splits Verified)

| Domain | Split Name | Role / Purpose | Speakers | Utterances | Audio Duration | Sample Rate | Audio Format | Manifest File |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Target (L2-ARCTIC)** | `train` | Adaptation Training (50%) | 12 (6M, 6F) | **13,451** | **13.33 h** (47,991.1 s) | 44.1 kHz | WAV | `data/manifest_train.jsonl` |
| **Target (L2-ARCTIC)** | `val` | Accent Validation & Tuning | 6 (3M, 3F) | **6,786** | **7.05 h** (25,364.5 s) | 44.1 kHz | WAV | `data/manifest_val.jsonl` |
| **Target (L2-ARCTIC)** | `test` | Unseen Accent Evaluation | 6 (3M, 3F) | **6,630** | **6.70 h** (24,109.9 s) | 44.1 kHz | WAV | `data/manifest_test.jsonl` |
| **Source (LibriSpeech)**| `replay_1000` | Continual Replay Buffer | Multi | **1,000** | **3.61 h** (12,999.7 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_replay_1000.jsonl` |
| **Source (LibriSpeech)**| `dev-clean` | Pareto Trade-off Tuning | 40 | **2,703** | **5.39 h** (19,396.1 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_dev_clean.jsonl` |
| **Source (LibriSpeech)**| `test-clean` | Catastrophic Forgetting Test | 40 | **2,620** | **5.40 h** (19,452.5 s) | 16.0 kHz | FLAC | `data/manifest_librispeech_test_clean.jsonl` |
| **Grand Total** | — | **Full Project Corpora** | — | **33,190** | **41.48 h** (149,313.8 s) | — | — | **6 Manifests in `data/`** |

---

## 2. Partitioning Rationale & Methodology

### 2.1 Strict Speaker-Disjoint Splitting (No Acoustic Leakage)
In Automatic Speech Recognition (ASR) accent adaptation, splitting utterances randomly across splits (`train_test_split`) causes severe **speaker memorization**. Models overfit to individual pitch, vocal tract geometry, and tempo rather than learning generalizable phonetic and acoustic shift patterns.

To evaluate true **accent generalization**, our target splits are strictly **speaker-disjoint**:
$$\text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{val}} = \emptyset, \quad \text{Speakers}_{\text{train}} \cap \text{Speakers}_{\text{test}} = \emptyset, \quad \text{Speakers}_{\text{val}} \cap \text{Speakers}_{\text{test}} = \emptyset$$
All evaluations on Validation and Test sets measure performance on **unseen speakers**.

### 2.2 Stratified & Orthogonal Balancing across Accents and Genders
L2-ARCTIC contains 24 non-native speakers across 6 first-language (L1) accents, with exactly 2 males (M) and 2 females (F) per accent. Male and female speakers exhibit major acoustic differences in fundamental frequency ($F_0$) and formant trajectories.

Our partitioning follows a multi-level stratified design:
1. **Target Training Set (50% data, 12 speakers)**:
   - Exactly **1 Male and 1 Female** from each of the 6 accents.
   - Result: 6 Males and 6 Females. Provides balanced acoustic priors for all target accents without gender bias.
2. **Validation Set (25% data, 6 speakers)**:
   - Exactly **1 unseen speaker per accent**.
   - Gender-balanced globally across the 6 accents (3 Males and 3 Females).
   - Serves as the benchmark for hyperparameter search (LoRA rank, learning rate, replay ratio) and early stopping without test set snooping.
3. **Test Set (25% data, 6 speakers)**:
   - Exactly **1 unseen speaker per accent**.
   - Gender-balanced globally across the 6 accents (3 Males and 3 Females).
   - Serves as the final benchmark for target WER gains and PEFT ranking.

---

## 3. Verified Empirical Statistics (L2-ARCTIC Target Domain)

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

## 4. Source Domain (LibriSpeech) Automation & Statistics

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

## 5. Directory Structure & Relative Path Portability

All manifests in `data/` use **relative paths** starting from the project root directory. The project workspace is laid out as follows:

```text
Project/
├── data/
│   ├── manifest_train.jsonl                      # 13,451 lines (L2-ARCTIC Train)
│   ├── manifest_val.jsonl                        #  6,786 lines (L2-ARCTIC Val)
│   ├── manifest_test.jsonl                       #  6,630 lines (L2-ARCTIC Test)
│   ├── manifest_librispeech_replay_1000.jsonl    #  1,000 lines (LibriSpeech Replay)
│   ├── manifest_librispeech_dev_clean.jsonl      #  2,703 lines (LibriSpeech Val)
│   ├── manifest_librispeech_test_clean.jsonl     #  2,620 lines (LibriSpeech Test)
│   └── split_summary.json
├── l2arctic_release_v5.0/                        # 24 Speaker folders (44.1kHz WAV)
│   ├── ABA/
│   ├── ...
│   └── ZHAA/
├── librispeech/                                  # 16kHz FLAC audio
│   ├── replay_1000/                              # 1,000 files
│   ├── dev-clean/                                # 2,703 files
│   └── test-clean/                               # 2,620 files
├── split_l2arctic.py                             # Script to partition L2-ARCTIC
├── prepare_librispeech.py                        # Script to stream & prepare LibriSpeech
└── DATA_SPLIT_README.md                          # This document
```

### Sample Manifest Line (Standardized Across All Splits):
```json
{
  "id": "EBVS_arctic_a0001",
  "audio": "l2arctic_release_v5.0/EBVS/wav/arctic_a0001.wav",
  "text": "Author of the danger trail Philip Steels etc",
  "duration": 3.914,
  "speaker_id": "EBVS",
  "accent": "Spanish",
  "gender": "M"
}
```

---

## 6. DataLoader & Audio Preprocessing for Whisper

### 6.1 Audio Resampling (Crucial: 44.1 kHz vs 16.0 kHz)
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

### 6.2 ASR Normalization Rule (WER Computation)
Whisper generates mixed-case text with punctuation, whereas L2-ARCTIC ground-truth transcripts contain upper/lower case text with minimal punctuation.  
**Always apply the official normalizer before WER computation**:
```python
from transformers.models.whisper.english_normalizer import BasicTextNormalizer
normalizer = BasicTextNormalizer()

clean_ref = normalizer(reference_text)
clean_hyp = normalizer(hypothesis_text)
```
