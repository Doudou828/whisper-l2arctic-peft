# Run the Whisper-small experiments on Linux or WSL

Use Python 3.10 or later and a CUDA-capable Linux environment for the joint pilot. From the repository root, run the launcher.

```bash
bash run_ubuntu_recovered.sh
```

The launcher first reuses a complete L2-ARCTIC release or archive from the checkout or its parent. Set `COURSE_ROOT` to use another directory containing the corpus, models, or prepared manifests. You can supply the release and an existing LibriSpeech tree explicitly.

```bash
bash run_ubuntu_recovered.sh --l2-zip /path/to/l2arctic_release_v5.0.zip --librispeech-root /path/to/LibriSpeech
```

If the L2 release is missing, the launcher restores it from the pinned public mirror using `curl` and verifies the speaker archive digests. It rebuilds the speaker manifests followed by the dual-disjoint manifests. It prepares LibriSpeech dev-clean, dev-other, test-clean, and the 1,000-recording replay set for the pilot. Scale selection uses the development recordings. Add test-other with `prepare_librispeech.py --subsets test-other` for the follow-up experiments.

The launcher installs missing Python dependencies in `.pilot-venv` and uses locally available Whisper-small weights or fetches them from Hugging Face. The pilot writes checkpoints and evaluation files under `runs/joint-pilot-18781-clean-other/`. After the sweep, open `pilot_report.html` or read `pilot_results.json` there. `PILOT.md` describes the pilot's configuration and stopping rules.

## Runnable pilot ZIP

For an existing runnable pilot ZIP containing `__main__.py`, launch it directly.

```bash
python3 /path/to/Whisper_Joint_LoRA_Pilot.zip
```

The default extraction directory is `whisper_joint_pilot/` under the current directory. Set `WHISPER_PROJECT_ROOT` to choose the extraction destination. Arguments after the ZIP filename are passed through to the shell launcher. The ZIP must include the mirror fetcher to download the corpus from scratch. An existing release or `--l2-zip` also works.

## Historical controls and report

The encoder-control and archive scripts read the earlier experiment configuration and predictions from the checkout's `runs/` and `results/`, or from `historical_inputs/` in an extracted evidence bundle. Set `WHISPER_HISTORICAL_ROOT` to point at a separate directory with these two subdirectories.

After the proposal branches finish, run `.pilot-venv/bin/python scripts/report_proposal.py`. Its default destination is `Whisper_Proposal_Results/` under the repository root. Set `WHISPER_REPORT_DIR` to choose another directory. The generated evidence archive includes environment details and instructions for reproducing the reported scores.
