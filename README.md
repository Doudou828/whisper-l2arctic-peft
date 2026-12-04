# Parameter-efficient adaptation of Whisper to non-native English

CMU 18-781 group project. We adapt `openai/whisper-small` to accented English
(L2-ARCTIC) with full fine-tuning, LoRA, adapters and prompt tuning under equal data,
and measure the WER gain on the target domain against the WER degradation (forgetting)
on LibriSpeech. Later stages study forgetting mitigations (replay, weight averaging,
EWC, distillation, ...), data-amount scaling and sequential adaptation.

The [Whisper-small experiment guide](PILOT.md) covers the calibrated LoRA pilot, fixed-seed confirmation, encoder controls, paired replay, and the data-amount and sequential studies.

The four-method comparison uses one decoding environment to rank pooled and sequential full fine-tuning, LoRA, encoder adapters and soft prompts. [Training, source provenance and evaluation](SEQUENTIAL_RANKING.md)

## Final report and experiment source

The [final report (PDF)](reporting/manuscript/18781_Project_Revised.pdf) compares the four methods under pooled and sequential training. To rebuild it, run `tectonic main.tex` from the [LaTeX source directory](reporting/manuscript/).

The [source inventory](as_run/SOURCES.tsv) maps the Windows and WSL experiment scripts to their archived files and SHA-256 hashes. The [Chinese report builder](reporting/chinese/README.md) regenerates the study summary and sequential ranking from aggregate measurements.

## Repository layout

| Path | Contents |
|---|---|
| `split_l2arctic.py`, `prepare_librispeech.py` | Speaker-disjoint L2-ARCTIC split and LibriSpeech subsets (see `DATA_SPLIT_README.md`) |
| `split_l2arctic_dual.py` | Speaker- **and** sentence-disjoint split used for all experiments (train 9,411 / val 1,007 / test 1,011 utts) |
| `scripts/asr_common.py` | Named eval/train sets, audio loading, Whisper EnglishTextNormalizer, WER with S/D/I and bootstrap CI |
| `scripts/eval_whisper.py` | Single resumable CUDA/MPS/CPU evaluator; local/Hub models, mergeable PEFT adapters or shallow soft prompts, English reports |
| `scripts/adapter_model.py` | AdapterHub SeqBn bottleneck adapters for Whisper (build / freeze by placement / save / load); counterpart to `soft_prompt.py` |
| `scripts/train_adapter.py` | Bottleneck-adapter training (encoder / decoder / both), early stopping on L2 val WER, optional SwanLab + Drive sync |
| `scripts/train_lora.py` | LoRA training (encoder / decoder / both), SpecAugment, early stopping on L2 val WER, source-domain monitoring |
| `scripts/train_soft_prompt.py`, `scripts/soft_prompt.py`, `scripts/training_checkpoint.py` | MPS/CUDA/CPU shallow decoder-input soft prompt training, power-loss recovery, and automatic matched baseline/adapted evaluation |
| `scripts/resample_l2arctic.py` | One-off 44.1 kHz → 16 kHz conversion of L2-ARCTIC |
| `scripts/colab_restore.sh` | Restore data + previous results on a fresh Colab runtime from Google Drive |
| `test_eval_whisper.py`, `test_soft_prompt.py` | Evaluation, prompt-gradient, label-alignment, save/reload, and cached-decoding checks |
| `EXPERIMENTS.md`, `EVALUATION_README.md` | English experiment log, Apple M5 baseline reproduction, and offline evaluation instructions |
| `requirements-eval.txt`, `requirements-eval-lock.txt` | Offline evaluator dependencies and installed B001 package versions |
| `results/<run>/` | WER, per-accent results, provenance, and per-utterance hypotheses; legacy and current schemas are documented in `EVALUATION_README.md` |
| `runs/<run>/` | Training configs, logs, summaries, and AdapterHub weight files (`pytorch_adapter.bin`, etc.) |

Datasets are not in the repository. Adapter metrics under `results/adapter_*` /
`results/grid_summary_a100` / `results/baseline_whisper-small_a100` and adapter
checkpoints under `runs/adapter_*` (including `pytorch_adapter.bin`) are tracked.
GitHub rejects single files over **100MB**, so oversized `pytorch_model_head.bin`
(~152MB) are listed in `.gitignore` and stay on Drive/local unless you enable
[Git LFS](https://git-lfs.com):

```bash
brew install git-lfs && git lfs install
git lfs track "runs/**/pytorch_model_head.bin"
# remove that path from .gitignore, then:
git add .gitattributes runs/**/pytorch_model_head.bin
git commit -m "Add large adapter head weights via Git LFS"
git push
```

There is one evaluation entry point: `scripts/eval_whisper.py`. The former local
`evaluate_whisper.py` has been consolidated into it. The two L2-ARCTIC split
scripts are successive preparation stages, not duplicate implementations:
`split_l2arctic.py` builds the speaker-disjoint manifests, then
`split_l2arctic_dual.py` filters them into speaker-and-prompt-disjoint manifests.
`scripts/resample_l2arctic.py` is optional offline audio preprocessing; evaluation
and training also resample during loading when needed.

**AdapterHub note.** Bottleneck-adapter checkpoints are residual AdapterHub modules
(not mergeable PEFT). Training uses `scripts/train_adapter.py` +
`scripts/adapter_model.py` (extra dependency: `pip install "adapters>=1.0.0"`).
Until `eval_whisper.py` loads AdapterHub adapters natively, reproduce the numbers
below with the AdapterHub-capable evaluation path used in the A100 runs
(greedy decode, EnglishTextNormalizer, corpus WER — same protocol as the table).
Extending the unified evaluator with an AdapterHub branch is the preferred next step
so all methods share one CLI.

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
python3 scripts/train_lora.py --out_dir runs/lora_enc_r32_lr2e-5_sa --lora_scope encoder --spec_augment \
    --rank 32 --alpha 64 --lr 2e-5 --patience 6
python3 scripts/eval_whisper.py --adapter runs/lora_enc_r32_lr2e-5_sa/best --sets l2_val ls_dev \
    --batch_size 64 --out_dir results/lora_enc_r32_lr2e-5_sa_eval
```

### Bottleneck adapter tuning (AdapterHub SeqBn)

Extra dependency (Colab / training env):

```bash
pip install "adapters>=1.0.0" swanlab
```

Training selects checkpoints on a `l2_val` **subset** (`--val_max_samples 256`).
After training, always run a **full** eval on `l2_val` / `l2_test` / `ls_dev` / `ls_test`
(that is the table below). Optional: `export SWANLAB_API_KEY=...` and pass `--swanlab`.
On a fresh machine, restore `runs/<name>/best/` from Google Drive before eval.

**A — encoder-only, bn=64, lr=1e-4 (selected default): train then eval**

```bash
python3 scripts/train_adapter.py \
  --out_dir runs/adapter_bn64_lr1e-4_a100 \
  --placement encoder --bottleneck_dim 64 --lr 1e-4 \
  --epochs 3 --batch_size 16 --grad_accum 1 \
  --eval_every 200 --val_max_samples 256 --src_dev_samples 0 \
  --eval_batch_size 8 --patience 3 --seed 18781

python3 scripts/eval_whisper.py \
  --adapter runs/adapter_bn64_lr1e-4_a100/best \
  --sets l2_val l2_test ls_dev ls_test \
  --batch_size 64 \
  --out_dir results/adapter_bn64_lr1e-4_a100
```

**B — encoder+decoder, bn=32, lr=1e-4: train then eval**

```bash
python3 scripts/train_adapter.py \
  --out_dir runs/adapter_bn32_lr1e-4_all_a100 \
  --placement all --bottleneck_dim 32 --lr 1e-4 \
  --epochs 3 --batch_size 16 --eval_every 200 --val_max_samples 256 \
  --src_dev_samples 0 --eval_batch_size 8 --patience 3 --seed 18781

python3 scripts/eval_whisper.py \
  --adapter runs/adapter_bn32_lr1e-4_all_a100/best \
  --sets l2_val l2_test ls_dev ls_test \
  --batch_size 64 \
  --out_dir results/adapter_bn32_lr1e-4_all_a100
```

**C — encoder+decoder, bn=64, lr=1e-4: train then eval**

```bash
python3 scripts/train_adapter.py \
  --out_dir runs/adapter_bn64_lr1e-4_all_a100 \
  --placement all --bottleneck_dim 64 --lr 1e-4 \
  --epochs 3 --batch_size 16 --eval_every 200 --val_max_samples 256 \
  --src_dev_samples 0 --eval_batch_size 8 --patience 3 --seed 18781

python3 scripts/eval_whisper.py \
  --adapter runs/adapter_bn64_lr1e-4_all_a100/best \
  --sets l2_val l2_test ls_dev ls_test \
  --batch_size 64 \
  --out_dir results/adapter_bn64_lr1e-4_all_a100
```

**D — decoder-only, bn=64, lr=1e-4 (matched capacity vs A): train then eval**

```bash
python3 scripts/train_adapter.py \
  --out_dir runs/adapter_bn64_lr1e-4_dec_a100 \
  --placement decoder --bottleneck_dim 64 --lr 1e-4 \
  --epochs 3 --batch_size 16 --eval_every 200 --val_max_samples 256 \
  --src_dev_samples 0 --eval_batch_size 8 --patience 3 --seed 18781

python3 scripts/eval_whisper.py \
  --adapter runs/adapter_bn64_lr1e-4_dec_a100/best \
  --sets l2_val l2_test ls_dev ls_test \
  --batch_size 64 \
  --out_dir results/adapter_bn64_lr1e-4_dec_a100
```

Other encoder-only grid cells (bn ∈ {32,64,128} × lr ∈ {1e-4,3e-4}) use the same
train → eval pattern; change `--bottleneck_dim` / `--lr` / `--out_dir` and point
`--adapter` / `--out_dir` at the matching `runs/` and `results/` names.

Grid search helper (optional; trains **and** evals each config on Colab):

```bash
bash scripts/grid_adapter.sh
DO_BASELINE=1 GRID_PRESET=placement_abcd bash scripts/grid_adapter.sh
```

`--adapter` for AdapterHub SeqBn checkpoints requires the AdapterHub load path in
`scripts/adapter_model.py` (install `adapters>=1.0.0`). If the unified
`eval_whisper.py` only documents PEFT/soft-prompt adapters, use an AdapterHub-capable
build of the evaluator (or extend it) so residual bottleneck adapters stay active
rather than PEFT `merge_and_unload`.

Historical adapter training environment: Colab Pro, NVIDIA A100 40GB, torch 2.x,
transformers 4.57.x, AdapterHub `adapters` 1.3. Effective batch 16, FP16 eval,
seed **18781**. Trainable params at bn=64 encoder-only (or decoder-only) ≈ **1.19M**
(0.49%); encoder+decoder bn=64 ≈ **2.38M**.

Historical LoRA training environment: Colab Pro, NVIDIA L4, torch 2.14, transformers 5.22, peft 0.21. The LoRA trainer remains CUDA-oriented. For local evaluation and soft prompt dependencies, install `requirements-eval.txt`; install a compatible `peft` package additionally when loading unmerged adapters.

### Strict soft prompt tuning on Apple Silicon

The soft prompt trainer uses the local `requirements-eval.txt` environment
(Transformers **4.57.1**). Only 20 continuous decoder-input vectors are trained:
`SOT → soft vectors → English → transcribe → no-timestamps → transcript`.
The encoder, decoder, positional embeddings and output vocabulary remain frozen.
This is shallow input prompt tuning, with **15,360** trainable parameters for
Whisper-small; it does not add per-layer key/value prefixes. The embedding width
remains 768; the decoder sequence gains 20 positions.

```bash
.venv/bin/python -u scripts/train_soft_prompt.py \
  --out-dir runs/soft_prompt_decoder_p20_lr1e-3_mps \
  --device auto --num-tokens 20 --lr 1e-3 --epochs 3 \
  --batch-size 4 --grad-accum 4 --eval-batch-size 8 --warmup-steps 50
```

This first configuration uses FP32, AdamW, no weight decay, gradient clipping at
1.0, and a cosine learning-rate schedule after warmup. It uses all 9,411 training
utterances and selects the best of three epochs by WER on all 1,007 validation
utterances. The frozen backbone stays in evaluation mode, without dropout or
SpecAugment. Trainable vectors are initialized from seeded random pretrained text
embeddings. Only transcript/EOS targets contribute to training loss.

At the end, the trainer automatically evaluates a fresh unadapted baseline and
the best soft prompt on `l2_test` and `ls_test` through the existing evaluator.
Both use `max_new_tokens=424`, leaving room for 20 prompt and four control tokens
within Whisper's 448 decoder positions. The historical 440-token baseline is
preserved. Target gain and source forgetting are written to the adapted run's
English `RESULTS.md` and `summary.json` under `results/`.

`--device auto` selects CUDA, then MPS, then CPU. Choose `--device cuda` or
`--device mps` explicitly as needed. Optimizer state is restored onto the selected
device, so a run can resume on another supported device.

`runs/<name>/log.jsonl` contains step losses and epoch validation WER;
`best/` stores the selected prompt, `last/` points to resumable state, and
`checkpoints/` keeps two checksummed, durable snapshots. Checkpoints publish
atomically every 10 optimizer updates and before validation. If power fails while
a save is in progress, training resumes from the most recent intact snapshot;
up to 10 updates may be repeated. Cached validation predictions are reused.
Validation caches in new runs record the prompt and evaluation inputs; after a
fallback to different weights, incompatible caches are preserved separately and
validation is recomputed.
`train_summary.json` is written after training (status `complete` after both
test-set evaluations).

Formal soft prompt runs automatically update the comparison table in
`EXPERIMENTS.md` at launch and after completion, including the selected validation
WER, two test WERs, target gain, source forgetting and training time. Individual
run details remain in their existing `runs/` and `results/` directories.

Resume with saved hyperparameters and no need to reconstruct the original
training command:

```bash
.venv/bin/python -u scripts/train_soft_prompt.py \
  --resume-run runs/soft_prompt_decoder_p20_lr1e-3_mps --device mps
```

Omit `--device` to use the saved device, or set it to `cuda` or `mps` to resume
there. When moving to another machine, copy the entire run directory (including
`checkpoints/`), prepare the same data and base model, and use `--model` if its
local path changed. Model and manifest content hashes must match; Transformers
4.57.1 is required. Install a CUDA-capable PyTorch build on NVIDIA machines.
Device changes are recorded in `sessions.jsonl` and may produce numerical
differences. All devices currently use FP32. A run lock prevents two trainers
from writing the same directory. Change
hyperparameters only in a new output directory and select using validation WER,
not test WER.

Ctrl+C or SIGTERM saves after the current optimizer update. After a hard power
loss, restart the command above manually; this does not install an OS startup
service. On a Mac, keep the lid open and optionally wrap the command in
`caffeinate -i` to prevent idle sleep.

Git stores training configuration, logs, validation metrics and final evaluation
reports. Checkpoint weights, `best/` and `last/` pointers, and `checkpoints/`
snapshots remain local; restore the complete run directory separately before
resuming or evaluating a prompt from a fresh clone.

## LoRA results (WER %, NVIDIA L4)

Protocol: greedy, Whisper EnglishTextNormalizer, corpus WER, 95% bootstrap CI (1000 utterance
resamples, seed 18781). Gain / forgetting are relative to the L4 baseline in
`results/baseline_whisper-small/` (L2 val 11.35 · L2 test 15.33 · LS dev 3.42 · LS test 3.39).
Model selection uses `l2_val` only (R5); test results of the other runs are reported for analysis.

Common setup: rank r with α = 2r, LoRA dropout 0.05, targets `q_proj k_proj v_proj out_proj fc1 fc2`
in every block of the selected stack(s), AdamW (wd 0.01), linear schedule with 100 warmup steps,
batch 16, ≤ 3 epochs (1,764 steps), bf16 autocast, validation on full `l2_val` every 100 steps,
early-stopping patience 4 (6 for lr 2e-5), seed 18781. SpecAugment (time/freq mask prob 0.05,
length 10) for encoder-only runs.

| Exp | Run | Place | r | lr | Trainable | Best step | L2 val | LS dev | L2 test | LS test | Δls_test (forget) | Δl2_test (gain) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | `lora_r32_lr5e-4` | enc+dec | 32 | 5e-4 | 12.98M (5.09%) | 0 | 11.35 | 3.42 | 15.33 | 3.39 | +0.00 | 0.00 |
| R1 | `lora_enc_r32_lr5e-4_sa` | encoder | 32 | 5e-4 | 5.31M (2.15%) | 200 | 10.64 | 4.40 | 14.64 | 4.35 | +0.96 | −0.69 |
| R2 | `lora_enc_r32_lr2e-4_sa` | encoder | 32 | 2e-4 | 5.31M (2.15%) | 600 | 10.29 | 4.25 | 13.13 | 4.07 | +0.68 | −2.20 |
| R3 | `lora_enc_r32_lr1e-4_sa` | encoder | 32 | 1e-4 | 5.31M (2.15%) | 1000 | 9.93 | 4.30 | 13.46 | 4.10 | +0.71 | −1.87 |
| R4 | `lora_enc_r32_lr5e-5_sa` | encoder | 32 | 5e-5 | 5.31M (2.15%) | 500 | 9.82 | 3.72 | **12.76** | 3.51 | +0.12 | **−2.57** |
| **R5** | `lora_enc_r32_lr2e-5_sa` (**selected**) | encoder | 32 | 2e-5 | 5.31M (2.15%) | 1100 | **9.63** | 3.66 | 12.81 | 3.52 | +0.13 | −2.52 |
| R6 | `lora_enc_r8_lr2e-5_sa` | encoder | 8 | 2e-5 | 1.33M (0.55%) | 1400 | 9.81 | **3.48** | 13.03 | **3.37** | **−0.02** | −2.30 |
| R7 | `lora_enc_r64_lr2e-5_sa` | encoder | 64 | 2e-5 | 10.62M (4.21%) | 700 | 9.94 | 3.70 | 13.08 | 3.52 | +0.13 | −2.25 |

Test-set 95% CIs: baseline L2 [14.24, 16.47] / LS [3.14, 3.64]; R5 L2 [11.77, 13.84] / LS [3.30, 3.78];
R6 L2 [11.95, 14.09] / LS [3.16, 3.60]. Per-run CIs and per-accent WER are in `results/<run>/summary.json`.

Per-accent L2 test WER (baseline → R5): Arabic 22.83 → 18.64, Hindi 6.82 → 5.78,
Korean 6.82 → 6.56, Mandarin 18.50 → 15.24, Spanish 9.03 → 9.29, Vietnamese 28.98 → 22.09.

Takeaways: encoder+decoder LoRA (R0) memorizes the 792 training sentences and never beats the
unadapted model, so all other runs are encoder-only. A low learning rate (≤ 5e-5) is the key
factor: forgetting drops from +0.7–1.0 to about +0.1 points while the L2 gain stays the largest.
Rank 32 is sufficient (r64 is not better); r8 keeps most of the gain with no forgetting.

LoRA numbers were produced on Colab with the pre-unification evaluator, kept as
`scripts/eval_whisper_legacy.py` (same protocol; legacy `summary.json` / `*.hyp.jsonl` schema
described in `EVALUATION_README.md`). Reproduce a test evaluation with:

```bash
python3 scripts/eval_whisper_legacy.py --adapter runs/lora_enc_r32_lr2e-5_sa/best \
    --sets l2_val l2_test ls_dev ls_test --batch_size 64 --out_dir results/lora_enc_r32_lr2e-5_sa_repro
```

LoRA adapter weights (`adapter_model.safetensors`) stay on Google Drive and are not tracked.

## Bottleneck adapter results (WER %, NVIDIA A100)

Protocol: greedy, Whisper EnglishTextNormalizer, corpus WER, seed 18781.
Adapted WERs were measured on A100 (full `l2_val` / `l2_test` / `ls_dev` /
`ls_test`). Gain / forgetting use the **same shared baseline as LoRA** in
`results/baseline_whisper-small/` (L2 val 11.35 · L2 test 15.33 · LS dev 3.42 ·
LS test 3.39), so PEFT methods are comparable in one table scale.

### Encoder-only grid (bn × lr)

| Run | Place | bn | lr | Best step | L2 val | L2 test | LS test | Δls_test (forget) | Δl2_test (gain) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adapter_bn64_lr1e-4_a100 (**A**, selected) | encoder | 64 | 1e-4 | 1000 | 10.46 | **11.85** | **3.82** | +0.43 | **−3.48** |
| adapter_bn128_lr1e-4_a100 | encoder | 128 | 1e-4 | 1200 | 10.34 | 11.96 | 4.08 | +0.69 | −3.37 |
| adapter_bn32_lr3e-4_a100 | encoder | 32 | 3e-4 | 600 | 10.69 | 11.96 | 3.75 | +0.36 | −3.37 |
| adapter_bn64_lr3e-4_a100 | encoder | 64 | 3e-4 | 1200 | 10.34 | 12.24 | 4.18 | +0.79 | −3.09 |
| adapter_bn32_lr1e-4_a100 | encoder | 32 | 1e-4 | 600 | 10.69 | 12.26 | 3.60 | +0.21 | −3.07 |
| adapter_bn128_lr3e-4_a100 | encoder | 128 | 3e-4 | 1000 | 10.26 | 12.54 | 5.29 | +1.90 | −2.79 |

### Placement study (matched lr=1e-4)

| Exp | Place | bn | Trainable (approx.) | L2 val | L2 test | LS test | Δls_test | Δl2_test |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **A** | encoder | 64 | ~1.19M | 10.46 | 11.85 | 3.82 | +0.43 | **−3.48** |
| **B** | enc+dec | 32 | ~capacity-controlled | 10.25 | **11.72** | 3.95 | +0.56 | −3.61 |
| **C** | enc+dec | 64 | ~2.38M | **10.17** | 12.28 | 3.73 | +0.34 | −3.05 |
| **D** | decoder | 64 | ~1.19M | 11.02 | 12.54 | 4.42 | +1.03 | −2.79 |

Takeaways: encoder-only bn64 lr1e-4 (**A**) is the robust default (strong L2 test, modest forgetting).
Decoder-only (**D**) underperforms A at matched capacity. Encoder+decoder bn64 (**C**) can look
better on val but worse on L2 test (early best step). Full tables and hypotheses live under
`results/grid_summary_a100/` and `results/adapter_*/`.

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
python -m unittest -v test_eval_whisper.py test_soft_prompt.py
python scripts/eval_whisper.py --sets l2_test ls_test --max_samples 2 \
  --out_dir results/smoke_local
```

Use a new result directory for each experiment. Historical result directories are kept for provenance.

## Full-parameter SFT on MPS, CUDA or CPU

`scripts/train_full.py` updates all 241,734,912 Whisper-small parameters, including
encoder and decoder. It uses FP32, non-reentrant gradient checkpointing and
AdamW with `foreach=False` to limit temporary memory. The default microbatch is
1 with 16 accumulation steps (effective batch 16); only transcript/EOS targets
contribute to loss. No SpecAugment is applied. These choices preserve the data,
effective batch and target masking used by the soft-prompt experiments.

```bash
.venv/bin/python -u scripts/train_full.py \
  --out-dir runs/full_sft_lr1e-5_mps --device mps \
  --lr 1e-5 --epochs 3 --batch-size 1 --grad-accum 16 \
  --eval-batch-size 8 --warmup-steps 50 --save-every 25
```

Use `--device cuda` on an NVIDIA machine. All devices currently use FP32. The
trainer shuffles the same 9,411 training utterances with seed 18781, validates on
all 1,007 validation utterances after each epoch and selects the lowest validation
WER. It then uses the existing `scripts/eval_whisper.py` on both complete test
manifests, with the same 424-token limit and matched baseline as soft prompts.
The baseline is reused after checking its saved protocol. No test result selects
the checkpoint.

```bash
.venv/bin/python -u scripts/train_full.py \
  --resume-run runs/full_sft_lr1e-5_mps --device mps
```

Resumption restores weights, Adam moments, scheduler, epoch/group position and
RNG. Model/data content hashes must match. `--model` permits base-model relocation;
copy the entire run directory, including ignored `checkpoints/`, when migrating.
Atomic checksummed snapshots retain the previous intact save; the default saves
every 25 optimizer updates and around validation. Up to 25 updates can be repeated
after sudden power loss. Ctrl+C/SIGTERM requests saving after the current update.
Full-model checkpoints require several GB each; weights and optimizer tensors
stay local and are excluded from Git. `train_summary.json` is written after
training; live progress is in `log.jsonl` and the process log. Reported MPS memory
is sampled during training, not a guaranteed peak or total unified-memory use.

Evaluate a selected full checkpoint separately with the unified evaluator:

```bash
.venv/bin/python scripts/eval_whisper.py --offline --device mps --dtype float32 \
  --model models/whisper-small --full-checkpoint runs/full_sft_lr1e-5_mps/best \
  --sets l2_test ls_test --batch-size 8 --max-new-tokens 424 \
  --output-dir results/full_sft_lr1e-5_mps \
  --baseline-summary results/baseline_whisper-small_mps_fp32_tokens424/summary.json
```

`--model` identifies the original tokenizer/base for provenance;
`--full-checkpoint` supplies the trained encoder/decoder weights. Its hashes are
recorded separately and verified against the training metadata. Full checkpoints,
LoRA adapters and soft prompts are mutually exclusive evaluator options.
