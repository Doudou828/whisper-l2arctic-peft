# Pooled and sequential ranking of four adaptation methods

This comparison ranks full fine-tuning, joint rank-32 attention LoRA, a width-64 encoder bottleneck adapter and a 20-token decoder soft prompt. The pooled fits use all 9,411 target training recordings together. Sequential fits visit Arabic/Hindi, Korean/Mandarin, then Spanish/Vietnamese. Each stage trains on its own pair for three epochs, with a fresh optimizer and the preceding deployment as its starting point. All four arms use target-only training.

The primary ranking uses corpus WER on the same 1,011 held-out L2 recordings after the final stage. Development and test each have a second ranking restricted to methods whose clean **and** other LibriSpeech WER increases are each at most 0.25 percentage points over base. Group scores cover the full six-speaker cohort after every stage, including groups still to come. There is one speaker per accent in each evaluation split.

## Held-out L2 results

LoRA had the lowest WER in both regimes, followed by the encoder bottleneck adapter (SeqBn), soft prompt and full fine-tuning. All six pairwise orderings were the same. Each WER uses the same 9,027 reference words. An independent check of all 8,088 prediction rows reproduced the reference identities, normalized transcripts and word-error distances.

| Method | 100% pooled WER (word errors) | Sequential final WER (word errors) | Sequential minus pooled, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Joint LoRA | 12.939% (1,168) | 13.260% (1,197) | +0.321 [−0.121, +0.789] |
| Encoder SeqBn | 13.338% (1,204) | 14.246% (1,286) | +0.908 [+0.235, +1.632] |
| Soft prompt | 13.814% (1,247) | 14.490% (1,308) | +0.676 [−0.246, +2.047] |
| Full fine-tuning | 15.575% (1,406) | 14.844% (1,340) | −0.731 [−1.527, +0.103] |

The estimated LoRA advantage over SeqBn was 0.399 percentage points when pooled (95% CI −0.165 to +0.976) and 0.986 after sequential training (+0.363 to +1.647). The sequential SeqBn advantage over soft prompt was 0.244 points (−0.758 to +1.465). Adjacent point estimates therefore give a more definite ordering than the intervals support. These are pointwise paired intervals over 172 prompts and six observed test speakers, with 5,000 bootstrap draws. The comparison uses one training seed and one accent order. Full fine-tuning completed all 579 stage-3 updates and retained the incoming stage-2 checkpoint on current-group development WER.

The ranking changed during training. Full fine-tuning led after Arabic/Hindi by ten word errors over LoRA. LoRA led after the second and third stages. Each row ranks the four deployed checkpoints on the same full held-out L2 cohort, including accents the model had yet to see in training.

| Most recent training group | First (WER) | Second (WER) | Third (WER) | Fourth (WER) |
| --- | --- | --- | --- | --- |
| Stage 1 · Arabic/Hindi | Full FT 14.313% | LoRA 14.423% | Prompt 14.534% | SeqBn 15.941% |
| Stage 2 · Korean/Mandarin | LoRA 13.404% | Prompt 14.014% | SeqBn 14.434% | Full FT 14.844% |
| Stage 3 · Spanish/Vietnamese | LoRA 13.260% | SeqBn 14.246% | Prompt 14.490% | Full FT 14.844% |

On the two earlier accent groups, final WER changed by an average of −0.276 percentage points for LoRA, +0.673 for SeqBn, +0.601 for prompt and +0.887 for full fine-tuning. Each group's reference point is its own WER immediately after training on it, and the two groups receive equal weight.

## Held-out LibriSpeech retention

Only the pooled soft prompt satisfied the +0.25 percentage-point limit on both source test sets. Every final sequential method exceeded the limit on at least one set. Unadapted Whisper had 3.379% WER on test-clean (2,620 recordings, 53,027 words) and 7.464% on test-other (2,939 recordings, 52,882 words). Positive changes below mean more word errors than unadapted Whisper.

| Method | Pooled clean Δ (pp) | Pooled other Δ (pp) | Sequential clean Δ (pp) | Sequential other Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| Joint LoRA | +0.060 | +0.395 | −0.008 | +0.304 |
| Encoder SeqBn | +0.568 | +1.441 | +0.728 | +1.965 |
| Soft prompt | +0.015 | +0.229 | +0.883 | +0.550 |
| Full fine-tuning | +2.257 | +4.563 | +1.250 | +2.848 |

The budget uses each observed WER change. On test-other, the pooled prompt's +0.229 point change had a pointwise 95% speaker-bootstrap interval of −0.017 to +0.465. Sequential LoRA's +0.304 had an interval of +0.022 to +0.585. Both intervals cross the budget boundary. Held-out eligibility describes these test recordings. Deployment selection uses development data.

## Development ranking and deployment selection

The unfiltered development order changed between the two regimes. For the 100% pooled fits it was LoRA (9.705% WER), SeqBn (10.366%), prompt (10.535%) and full fine-tuning (12.440%). After the final sequential stage it was LoRA (10.098%), prompt (10.624%), SeqBn (10.972%) and full fine-tuning (11.297%). Prompt and SeqBn exchanged places on development and finished in the same order across regimes on test.

The development selection rule chose LoRA in both regimes. Relative to unadapted Whisper, its dev-clean/dev-other WER changes were +0.122/−0.033 percentage points when pooled and +0.057/−0.144 after sequential training. Both deployments exceeded the test-other budget. Pooled prompt was the only method to meet both held-out budgets across the eight candidates.

## Inputs

Run commands from the checkout root. Python 3.11+ and an NVIDIA CUDA GPU are required for fitting and decoding. The common evaluation environment used CUDA PyTorch 2.8.0+cu129, Transformers 4.57.6, AdapterHub `adapters==1.3.0`, PEFT 0.22.0, jiwer 4.0.0 and the audio/tokenizer dependencies in the evaluation guide. Install these in the environment running the commands. The older pilot environment is specified separately. [Pilot and pooled recipes](PILOT.md) · [Evaluation setup](EVALUATION_README.md)

- Restore the model and processor for `openai/whisper-small` revision `973afd24965f72e36ca33b3055d56a652f456b4d` at `models/whisper-small/`. [Pinned Whisper snapshot](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d)
- Restore the speaker- and prompt-disjoint L2 manifests and their audio. The pinned L2-ARCTIC v5.0 mirror revision is `cc02fd37197966e5de11ad737f7affd577c61992`. The stage counts are 3,165/335/323, 3,165/336/344 and 3,081/336/344 for train/dev/test. [L2 restoration and partitioning](DATA_SPLIT_README.md) · [Pinned L2 mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/cc02fd37197966e5de11ad737f7affd577c61992)
- Restore all four LibriSpeech splits under `librispeech/<split>/<id>.flac`. Dev-clean/dev-other contain 2,703/2,864 utterances and test-clean/test-other contain 2,620/2,939. The provenance receipt records SHA-256 for each upstream shard, manifest, FLAC collection and decoded PCM collection. [LibriSpeech checksums](protocols/sequential_18781/librispeech.json) · [Pinned OpenSLR distribution](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1)
- Restore the 100% pooled fits, their original development and test evaluation summaries and predictions, and `runs/data_efficiency_18781/{data_efficiency_results.json,fit_sft_100/config.json}`. For decoding, restore the original immutable weights at the project-relative suffix of the checkpoint path in each pooled summary. For sequential LoRA, restore the three `runs/proposal-sequence-18781/lora/stageN/{merged/,train_summary.json}` selections or run `python scripts/proposal_sequence.py --method lora --stage N` for N=1,2,3 in order. The earlier experiment guide gives the pooled training commands. [Pooled grid and sequential LoRA](PILOT.md)

## Reproduce the fits

First create the three accent-pair partitions and regenerate nine full-epoch permutations. The order script reproduces the original four-worker LoRA DataLoader and checks all nine retained complete-batch prefixes. Full FT and prompt keep the trailing partial batch per their pooled recipes. Encoder SeqBn and LoRA use complete batches.

```sh
python scripts/prepare_followup_manifests.py
python scripts/freeze_sequential_sft_prompt_order.py
python scripts/prepare_sequential_ranking.py --verify-librispeech
```

Preparation verifies the backbone, trainer source files, partitions, data order, evaluator and archived pooled results. For a newly trained pooled grid in a fresh run directory, pass `--regenerated-pooled` to record its fingerprint. Verified original inputs and predeclared selection rules are in the protocol directory. The publication incorporates the Windows writable-handle checkpoint flush in the shared checkpoint writer and records its hash in the local reproduction protocol. [Frozen comparison](protocols/sequential_18781/comparison.json) · [Full FT and prompt rules](protocols/sequential_18781/full_and_prompt.json)

Full FT and prompt training used Transformers 4.57.1, FP32, effective batch 16, and physical batches of 1 and 4 respectively. Each stage scores its incoming deployment and the end of all three epochs on the complete current-pair development set, with FP32 greedy decoding in batches of 16 and a 424-token limit. It deploys the earliest minimum. The stage entry point runs on Windows or Linux CUDA, verifies the incoming checkpoint and reuses a completed deployment after validating its weight hash.

```sh
python scripts/fit_frozen_sequential_stage.py prompt 1
python scripts/fit_frozen_sequential_stage.py sft 1
python scripts/verify_sequential_memory_placement.py sft
python scripts/fit_frozen_sequential_stage.py prompt 2
python scripts/fit_frozen_sequential_stage.py sft 2 --memory-placement pinned
python scripts/fit_frozen_sequential_stage.py prompt 3
# Run the final Full FT stage in the WSL project with the selected stage-2 weights and receipts.
python scripts/fit_frozen_sequential_stage.py sft 3 --memory-placement pinned
# Return the selected weights and receipts to the common Windows reporting workspace.
python scripts/transfer_sequential_stage.py sft 3 --destination-project /path/to/windows/project
python scripts/verify_sequential_sft_prompt.py
```

Full FT stages 2 and 3 use pinned host memory for the persistent AdamW moments, selected gradients, and decoder storage during validation. CUDA performs the gradient additions and optimizer updates. The fallback uses the same physical and effective batches and FP32 validation. Its qualification check reproduced the raw transcript and token-limit flag on two 32-recording comparisons, and matched four optimizer updates bit for bit for the checked gradients, clipping norm, parameters and moments. The portable command regenerates the proof against stage 1 before enabling that mode. All three prompt stages used device-resident training and validation. [Full FT verification](protocols/sequential_18781/native_lowmem_sft_verified.json) · [Prompt verification](protocols/sequential_18781/native_lowmem_prompt_verified.json)

Two Windows full-FT stage-3 attempts were retired before the first epoch-end validation. An ordinary attempt took 18.001 seconds per update over ten updates, exceeding the 15-second threshold declared at update 87. The next attempt used pinned memory and took 55.480 seconds per update over six timed updates. It stopped at update 17.

The WSL stage-3 fit restarted from the selected stage-2 weights and frozen order with seed 18783. All 336 incoming development hypotheses and token-limit flags matched Windows. The first three ordered batches, losses and gradient norms passed their checks. They averaged 48.191 seconds per update against a 25-second target. The recorded decision continued the live model, optimizer, scheduler and random state at update 3. The selected checkpoint is transferred with SHA-256 verification for common Windows held-out evaluation. [Cross-host qualification](protocols/sequential_18781/sft_stage3_wsl_qualification.json) · [Continuation decision](protocols/sequential_18781/sft_stage3_wsl_continuation.json)

Encoder SeqBn stage 1 used WSL, physical/effective batch 16, BF16 autocast and batch-32 current-group validation. From the prepared project, run the following WSL command in the AdapterHub environment.

```sh
python scripts/train_sequential_encoder_adapter.py --stage 1 --microbatch 16 --memory-cap-mib 10240
```

For native Windows continuation, restore the verified `stage1/deployment.json` and its selected checkpoint. When moving files between systems, copy the content of the WSL `stage1/best` symlink so the relative path in the receipt still resolves. Stages 2 and 3 use BF16, physical/effective batch 16 and the same verified training-order indices. Their predeclared primary selection uses full current-group validation at batch 4. They also record validation at batches 8 and 32 and the selected epoch under each. All final deployments then use the common evaluation below. [Stage 1 protocol](protocols/sequential_18781/encoder_adapter.json) · [Continuation protocol](protocols/sequential_18781/encoder_adapter_continuation.json)

```sh
python scripts/train_sequential_encoder_adapter_windows.py --stage 2 --check
python scripts/train_sequential_encoder_adapter_windows.py --stage 2 --microbatch 16 --comparison-batch 32 --memory-cap-mib 10240
python scripts/train_sequential_encoder_adapter_windows.py --stage 3 --check
python scripts/train_sequential_encoder_adapter_windows.py --stage 3 --microbatch 16 --comparison-batch 32 --memory-cap-mib 10240
```

## Common evaluation and analysis

Use a single evaluation environment for the new base, all four pooled checkpoints, and all twelve sequential deployments. The controller waits for the stage receipts, verifies checkpoint fingerprints, and permits held-out decoding after every selection is fixed. It deduplicates identical deployed checkpoints and resumes interrupted evaluation folders. Fit, decode and training-stage validation are distinct operations. Fit and decode commands on the same native host share a project-local GPU lock, configurable with `--gpu-lock`.

```sh
python scripts/redecode_sequential_method_ranking.py --bounded-reporting
python scripts/verify_pooled_redecode.py
python scripts/score_sequential_method_ranking.py
python scripts/audit_sequential_predictions.py --output runs/sequential-method-ranking-18781/independent_prediction_audit.json
python scripts/report_sequential_method_ranking.py --output Whisper_Proposal_Results
```

Greedy reporting uses FP16, batch 32, one beam, at most 424 new tokens, the pinned Whisper English normalizer, and corpus word-error counts. The common-runtime base and matched pooled checksums are recorded alongside the new stage results. The separate pooled redecode audit compares archived and new normalized hypotheses by ID. With complete per-utterance predictions, stage manifests, the spelling normalizer and the registry, the scoring and independent audit run entirely on CPU.

The optional `--bounded-reporting` flag uses a CUDA allocator ceiling when free GPU memory is constrained. Install `psutil` in the common evaluation environment for its child-process watchdog. Qualification checks 96 recordings from each of the three development sets against the ordinary common baseline. At 3,100 MiB, all 288 matched on recording ID, normalized transcript, token-limit flag and per-utterance edit counts. The same evaluator, FP16 kernels, physical batch 32 and token limit apply. The controller preserves original physical batch boundaries on a resumed decode. Omitting the flag runs the ordinary allocation path. [Development qualification](protocols/sequential_18781/bounded_reporting_qualification.json)

Under tighter memory limits, the reporting worker stored dormant FP16 decoder weights on the host during encoder computation and restored the immutable cross-attention keys and values to CUDA for each decoder layer. Before the first scientific use on the final SeqBn test evaluation, eight qualification checks covered the base model and all four adaptation methods. All 556 recording comparisons, including overlapping cohorts and long LibriSpeech utterances, matched the same-host reference on raw and normalized transcripts, token-limit flags and edit counts. Peak live CUDA allocation across those checks was 1,061.4 MiB. [Cache relocation qualification](protocols/sequential_18781/relocated_reporting_qualification.json)

To enable that storage mode on a new host, first run the ordinary and relocated controls together using the same evaluation environment. The second command rechecks all saved control outputs on CPU. The final command uses ordinary or capped reporting when space permits and the qualified cache relocation when memory is tighter.

```sh
python scripts/relocated_sequential_reporting.py --qualify --wait
python scripts/relocated_sequential_reporting.py --verify
python scripts/redecode_sequential_method_ranking.py --relocated-reporting
```

During SeqBn stage-2 test evaluation, the 3,100 MiB standard-cache ceiling ran out of memory on test-other. Before resuming with a 3,800 MiB ceiling, the evaluator reproduced all 32 ordinary predictions on a saved test-clean batch that included a recording reaching the 424-token limit. The wider-cap control reproduced 87 errors over 718 words and retained at least 988 MiB of free GPU memory. The eight pooled and final held-out evaluations had already finished. [Wider standard-cache qualification](protocols/sequential_18781/wider_standard_reporting_qualification.json)

To allow this recovery in the sequential controller, add `--wider-standard-reporting` to the reporting command. The controller checks for a recorded out-of-memory failure on the same output, runs the 32-recording control and rechecks available GPU memory before resuming.

The run directory contains `evaluation_paths.json`, `sequential_method_ranking.json` and four CSVs covering scores, accent groups, paired effects and the pooled step-zero sensitivity. The independent audit recomputes normalized strings and word edit distances. Old-group forgetting is each prior group's current WER minus its WER just after learning that group, averaged equally across prior groups. The sensitivity lets each pooled method retain unadapted Whisper if it ties or improves upon its selected checkpoint on pooled L2 development.

All six method pairs use 5,000 paired cluster-bootstrap draws seeded at 18781. L2 sampling clusters all six speakers' recordings for each prompt. LibriSpeech sampling clusters recordings by speaker. For each pair the analysis estimates both within-regime gaps and the sequential-minus-pooled change in gap on matched recordings. Intervals are pointwise, conditional on the observed speakers, selected fits, seed and accent order. The two regimes use each method's specified optimizer resets and checkpoint schedules.
