"""Package the Whisper experiment inputs, code, predictions, and scoring evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = Path("/mnt/c/Users/Dongfeng Li/Documents/Codex/2026-11-24/new-chat/work/joint")
HISTORICAL = ("baseline_whisper-small", "baseline_whisper-small_a100", "lora_enc_r8_lr2e-5_sa",
              "lora_enc_r32_lr2e-5_sa", "adapter_bn64_lr1e-4_a100")
TEXT_EXT = {".py", ".json", ".jsonl", ".md", ".txt", ".csv", ".html", ".png", ".sh", ".yaml", ".yml"}
RUN_NAMES = ("joint-pilot-18781-clean-other", "joint-confirmation-18781-18783", "paired_adapter_18781",
             "paired_A0", "paired_A1", "data_efficiency_18781", "proposal-sequence-18781", "encoder-controls-18781",
             "sequential-method-ranking-18781", "sequential_sft_prompt_18781", "sequential_encoder_adapter_18781")

README = """# Reproducing the Whisper-small experiments

This archive preserves the executable source, exact input manifests, historical controls, completed prediction JSONL files, per-dataset metrics, training logs in JSONL, checkpoint metadata, and aggregate results. Training audio, Hugging Face tokenizer/weights, optimizer tensors, and learned weights are external. Original workstation paths in provenance record where a job ran. All archive member names are relative.

## Verify the published decodes without a GPU

From the extracted archive, run the following against the downloaded ZIP with standard-library Python 3.10 or newer.

    python3 scripts/package_proposal.py --audit /path/to/experiment-code-and-protocols.zip

The audit validates every member against SHA-256, checks each recording ID is unique within its decode, recomputes corpus WER from substitutions, deletions, insertions and reference words, and compares it with the stored full-precision metric. For the primary 95% paired confidence intervals, install NumPy and run:

    python3 scripts/package_proposal.py --paired-check .

This reuses the original scorer and complete JSONL predictions for all three seeds and both fixed policies, with 5,000 paired draws and seed 18781. It checks the original corpus WERs, error differences, cluster counts, and confidence intervals. L2 draws sample prompts and LibriSpeech draws sample speakers. The self-contained pilot trade-off figure is embedded as SVG in runs/joint-pilot-18781-clean-other/pilot_report.html.

## Environment

The experiments ran on Ubuntu-Recovered WSL2 with an RTX 5090. environments/context.json records runtime and driver versions; environments/*-packages.txt lists effective installed distributions. The system /usr/bin/python3 (3.12.3) runs the standard-library data-efficiency controller. No ML package is required by that controller itself. Training and inference use two project-local environments based on Python 3.12.11. Both original venvs inherited CUDA PyTorch 2.8.0+cu129 and other listed dependencies from the same Conda Python. These manifests record the actual installations; installing all inherited, unrelated packages is unnecessary.

For a clean machine, first install a compatible NVIDIA driver and the CUDA 12.9 PyTorch 2.8.0 build used in the experiments. Create .pilot-venv and .adapter-venv under the experiment root with Python 3.12.11. Install the versions of NumPy, SciPy, soundfile, jiwer, tqdm, datasets, huggingface-hub, safetensors, accelerate and matplotlib listed in the snapshots. The pilot uses transformers 4.57.1 and peft 0.22.0. AdapterHub uses adapters 1.3.0 and transformers 4.57.6. The 424-token data-amount evaluator uses the AdapterHub interpreter plus a private PEFT overlay:

    .adapter-venv/bin/python -m pip install --no-deps --target .pilot-cache/fraction_eval_dependencies 'peft==0.22.0'

For reproducible scoreboard verification, use the saved transcripts. GPU versions, floating-point kernels and generation tie breaks can affect a retraining result. Rebuilding the HTML report also requires a plotting-capable venv. The original Linux project path is /home/dfli/18781/whisper_joint_pilot.

## Inputs and fresh reruns

Keep the extracted evidence intact and use a separate clean project tree for retraining. Copy scripts/, data/, results/, historical_inputs/, the root Python and shell scripts, requirements-eval.txt, and .pilot-cache/prepare_l2_mirror.py into the clean tree. Copy the scripts and fixed audit inputs from runs/paired_adapter_18781/ (expected_exposure.json, transcript_audit.json, audio_label_spotcheck.json, source_disjointness.json). Leave all saved completion markers, attempt directories, selected checkpoints, and timings in the evidence tree. The included archived prediction and training-config subset is the input to the optional R6 historical comparison. WHISPER_HISTORICAL_ROOT can point the encoder-control script at an equivalent source repository. Fresh and historical predictions are kept distinct.

1. Fetch the official openai/whisper-small revision 973afd24965f72e36ca33b3055d56a652f456b4d into models/whisper-small, using huggingface_hub.snapshot_download with local_dir, revision, and allow_patterns=["*.json","merges.txt","model.safetensors"]. The full weight SHA-256 is 1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b. The model contains 12 encoder and 12 decoder layers.
2. Run python3 .pilot-cache/prepare_l2_mirror.py from the clean project root to recreate the pinned L2-ARCTIC v5.0 layout, or supply the same corpus locally. The fetcher validates the 24 speaker archives, prompts, and license. Rerunning into an already complete raw tree is unnecessary. Run split_l2arctic.py then split_l2arctic_dual.py. Recreate the LibriSpeech audio with .pilot-venv/bin/python prepare_librispeech.py --subsets replay val dev-other test test-other or restore local lossless files at their published manifest paths. The OpenSLR/Hugging Face test-other revision and verification digests are in data/followup_18781/libri_test_other_provenance.json. Compare the regenerated canonical and nested manifest SHA-256 values with the packaged protocols. Use the packaged recording IDs to recover the exact replay buffer if a dataset streaming order changes.
3. Generate nested training fractions and accent partitions with python3 scripts/prepare_followup_manifests.py. The canonical L2 train/val/test counts are 9,411/1,007/1,011. LibriSpeech replay/dev-clean/dev-other/test-clean/test-other counts are 1,000/2,703/2,864/2,620/2,939.
4. Run .pilot-venv/bin/python scripts/run_joint_pilot.py --model models/whisper-small --seed 18781 --eval-batch-size 32. Run .pilot-venv/bin/python scripts/run_fixed_confirmation.py and then .pilot-venv/bin/python scripts/summarize_confirmation.py. The two policies use fixed gates for all three seeds. The original corrected WSL wrapper, PILOT.md, and WSL_RUN.md are included for context.
5. Run .adapter-venv/bin/python runs/paired_adapter_18781/run.py and .pilot-venv/bin/python scripts/run_proposal_sequence.py. The original GPU jobs ran serially. The replay controller audits exposure and summarizes matched predictions. The sequential controller fits all four methods and the pooled control, decodes with the frozen policy, and scores every stage.
6. Run .pilot-venv/bin/python scripts/run_encoder_controls.py freeze, followed by its train-evaluate and analyze phases. Its native joint comparison uses the existing pooled-native-lora-test evaluation from the sequential branch. Run /usr/bin/python3 scripts/run_data_efficiency.py after both the pilot and A0 fit exist, then .adapter-venv/bin/python scripts/summarize_data_efficiency.py. The figure and CSV from that summary preserve numeric precision beyond displayed rounding.
7. For the four-method ranking, run the SFT/prompt and encoder-adapter stage trainers, decode every deployment with python3 scripts/run_sequential_method_ranking.py --wait-for-fits, then run .pilot-venv/bin/python scripts/score_sequential_method_ranking.py. The decoder reuses the full-data pooled scores and evaluates all sequential arms using the same 424-token protocol.
8. Run .pilot-venv/bin/python scripts/report_proposal.py for the aggregate report from the completed runs; WHISPER_REPORT_DIR controls the output destination when supported by the report script. On a relocated installation, re-running the branch controllers writes evaluation path registries for the local tree.

The large retained checkpoints are under the original workstation runs/ tree; environments/external_weights.json records their relative locations and file sizes at packaging. The pilot and confirmation checkpoint JSON records additionally supply their exact best-adapter SHA-256 digests. Rescoring transcripts needs no audio or weights; recreating inference or measuring the original trained checkpoint bytes requires those files. Audio source manifests supply paths relative to the project. Absolute paths in original run metadata are present for provenance.
"""

def environment_snapshot():
    saved = ROOT / "environments"
    if (saved / "context.json").is_file():
        return {p.relative_to(ROOT).as_posix():p.read_text() for p in saved.iterdir()
                if p.suffix in {".txt",".json"} and p.name != "external_weights.json"}
    code = (
        "import importlib.metadata as m,json,platform,sys;"
        "p={};"
        "[(p.setdefault(d.metadata['Name'].lower(),d.version)) for d in m.distributions() if d.metadata.get('Name')];"
        "print(json.dumps({'python':sys.version,'platform':platform.platform(),'packages':p}))"
    )
    files, context = {}, {}
    for label, executable in (("pilot-venv", ROOT/".pilot-venv/bin/python"),
                              ("adapter-venv", ROOT/".adapter-venv/bin/python"), ("system-python", Path("/usr/bin/python3"))):
        if not executable.is_file():
            raise FileNotFoundError(f"Missing original {label} interpreter: {executable}")
        info=json.loads(subprocess.check_output([str(executable), "-c", code], text=True))
        packages=info.pop("packages")
        context[label]={**info,"executable":str(executable)}
        files[f"environments/{label}-packages.txt"]="".join(f"{name}=={version}\n" for name,version in sorted(packages.items()))
    gpu = subprocess.run(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],
                         capture_output=True,text=True,check=False)
    context["gpu"]=gpu.stdout.strip()
    context["fraction_evaluation_overlay"]="peft==0.22.0; install with --no-deps into .pilot-cache/fraction_eval_dependencies"
    files["environments/context.json"]=json.dumps(context,indent=2)+"\n"
    return files

def collect_files():
    files={}
    def include(path, arc=None):
        if path.is_file():
            files[arc or path.relative_to(ROOT).as_posix()]=path
    for p in ROOT.glob("*.py"): include(p)
    for label in ("PILOT.md","WSL_RUN.md","run_ubuntu_recovered.sh","requirements-eval.txt",
                  ".pilot-cache/prepare_l2_mirror.py",".pilot-cache/l2-v5/source.json"):
        include(ROOT/label)
    for folder in ("scripts","data","results"):
        for p in (ROOT / folder).rglob("*"):
            if p.suffix.lower() in TEXT_EXT: include(p)
    weights=[]
    for label in RUN_NAMES:
        for p in (ROOT/"runs"/label).rglob("*"):
            if p.name.endswith((".safetensors",".bin",".pt",".pth")) and p.is_file():
                weights.append({"file":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size})
            if p.suffix.lower() in TEXT_EXT and not p.name.endswith(".pending"):
                include(p)
    # Keep development/test reconstructions and old paired controls separable by hardware/cohort.
    loc=Path(os.environ.get("WHISPER_HISTORICAL_ROOT", ROOT/"historical_inputs" if (ROOT/"historical_inputs").is_dir() else ORIGINAL))
    if not (loc/"runs"/HISTORICAL[2]/"config.json").is_file():
        raise FileNotFoundError(f"Historical experiment inputs missing: {loc} (set WHISPER_HISTORICAL_ROOT)")
    for run in HISTORICAL:
        for folder in ("results","runs"):
            src=loc/folder/run
            for p in src.glob("*"):
                if p.suffix in (".json",".jsonl") and p.is_file():
                    include(p, "historical_inputs/"+p.relative_to(loc).as_posix())
    include(loc/"EXPERIMENTS.md","historical_inputs/EXPERIMENTS.md")
    return files,sorted(weights,key=lambda w:w["file"])

def build_archive(archive: Path):
    """Write a completed code-and-evidence ZIP atomically; return its path."""
    archive=Path(archive)
    archive.parent.mkdir(exist_ok=True,parents=True)
    files,weights=collect_files()
    generated=environment_snapshot()
    generated["README.md"]=README
    old_inventory=ROOT/"environments/external_weights.json"
    if not weights and old_inventory.is_file():
        weights=json.loads(old_inventory.read_text())
    generated["environments/external_weights.json"]=json.dumps(weights,indent=2)+"\n"
    with NamedTemporaryFile(dir=archive.parent,prefix=archive.name+".",suffix=".tmp",delete=False) as handle:
        temp=Path(handle.name)
    try:
        sums={}
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
            for name,p in sorted(files.items()):
                data=p.read_bytes()
                z.writestr(name,data)
                sums[name]=hashlib.sha256(data).hexdigest()
            for name,content in generated.items():
                data=content.encode("utf-8")
                z.writestr(name,data)
                sums[name]=hashlib.sha256(data).hexdigest()
            z.writestr("SHA256SUMS","".join(f"{h}  {name}\n" for name,h in sorted(sums.items())))
        temp.replace(archive)
    finally:
        temp.unlink(missing_ok=True)
    return archive

def audit(archive: Path):
    """Verify ZIP integrity, plus independent WER reconstruction for each complete decode."""
    total_sets=total_predictions=0
    with ZipFile(archive) as z:
        members=set(z.namelist())
        assert len(members)==len(z.namelist()), "Duplicate members"
        sums={name:h for h,name in (l.split("  ",1) for l in z.read("SHA256SUMS").decode().splitlines())}
        assert set(sums)==members-{"SHA256SUMS"}, "File inventory mismatch"
        for name,digest in sums.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError(f"Digest mismatch: {name}")
        required=("scripts/run_joint_pilot.py","scripts/train_adapter.py","scripts/run_fixed_confirmation.py",
                  "scripts/prepare_followup_manifests.py","scripts/run_encoder_controls.py",
                  "scripts/run_data_efficiency.py","scripts/summarize_data_efficiency.py","scripts/score_proposal_sequence.py",
                  "runs/paired_adapter_18781/expected_exposure.json","historical_inputs/results/lora_enc_r8_lr2e-5_sa/l2_test.hyp.jsonl",
                  "results/baseline_whisper-small/l2_val.hyp.jsonl","data/followup_18781/libri_test_other_provenance.json")
        for name in required:
            if name not in members: raise ValueError(f"Missing required member: {name}")
        for name in sorted(members):
            if not name.endswith(".metrics.json"):continue
            path=PurePosixPath(name)
            summary=path.parent/"summary.json"
            if str(summary) not in members:continue
            if json.loads(z.read(str(summary))).get("status")!="complete":continue
            pred=name.removesuffix(".metrics.json")+".predictions.jsonl"
            metric=json.loads(z.read(name))
            counts=Counter()
            ids=set()
            for raw in z.open(pred):
                row=json.loads(raw)
                key=row["id"]
                if key in ids: raise ValueError(f"Duplicate recording {key} in {pred}")
                ids.add(key)
                counts.update({k:row[k] for k in ("hits","substitutions","deletions","insertions")})
            words=counts["hits"]+counts["deletions"]+counts["substitutions"]
            errors=counts["insertions"]+counts["deletions"]+counts["substitutions"]
            if len(ids)!=metric["utterances"] or words!=metric["reference_words"] or not math.isclose(100*errors/words,metric["wer_percent"],abs_tol=1e-10):
                raise ValueError(f"WER/count mismatch: {pred}")
            total_sets+=1
            total_predictions+=len(ids)
    print(f"Verified {len(sums)} SHA-256 digests, {total_sets} completed dataset decodes, {total_predictions:,} recording predictions.")

def paired_check(extracted_root: Path):
    from summarize_confirmation import dataset_statistics
    from run_fixed_confirmation import DATA
    directory=extracted_root/"runs/joint-confirmation-18781-18783"
    paths=json.loads((directory/"evaluation_paths.json").read_text())
    expected=json.loads((directory/"confirmation_results.json").read_text())
    for split,datasets in DATA.items():
        for seed,v in paths[split]["seeds"].items():
            folders={k:extracted_root/path for k,path in {"base":paths[split]["base"],**v}.items()}
            for dataset,(_,stem) in datasets.items():
                stats=dataset_statistics(dataset,extracted_root/"data"/f"manifest_{stem}.jsonl",folders)
                if stats!=expected["splits"][split][seed][dataset]:
                    raise ValueError(f"Paired statistics mismatch for {split}/{seed}/{dataset}")
    print("Reproduced all paired fixed-policy results on the six development and test datasets for all three seeds.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--build",type=Path)
    actions.add_argument("--audit",type=Path)
    actions.add_argument("--paired-check",type=Path)
    args=parser.parse_args()
    if args.build is not None:
        print(build_archive(args.build))
    elif args.audit is not None:
        audit(args.audit)
    else:
        paired_check(args.paired_check.resolve())

if __name__=="__main__":
    main()
