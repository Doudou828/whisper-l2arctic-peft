"""Train one Whisper-small attention-only adapter and select gate policies on development audio."""
import argparse
from contextlib import contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from split_l2arctic import SPLIT_SPEAKERS
from scripts.model_snapshot import model_files, resolve_model

GLOBAL = tuple((g, g, g) for g in (0, .125, .25, .5, .75, .875, 1))
GROUPED = ((0, 0, 0), (.5, .5, .5), (1, 1, 1), (1, 0, 0),
           (1, 1, 0), (1, 0, 1), (.5, 1, 1))
BUDGETS = (.10, .25, .50)
TARGET = "l2_val_dual"
CLEAN = "libri_dev_clean"
OTHER = "libri_dev_other"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_hash(handle)


def stream_hash(handle):
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def records(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def verify_data(root, clean_only):
    # Use the L4 IDs and references from the verified historical prediction files.
    splits = {"train": ("train_dual", 9411), "val": ("val_dual", 1007),
              "test": ("test_dual", 1011), "ls_dev": ("librispeech_dev_clean", 2703)}
    if not clean_only:
        splits["ls_other"] = ("librispeech_dev_other", 2864)
    manifests = {k: root / "data" / f"manifest_{stem}.jsonl" for k, (stem, _) in splits.items()}
    missing = [str(p) for p in manifests.values() if not p.is_file()]
    if missing:
        raise ValueError("Missing manifests:\n" + "\n".join(missing))
    evidence = {}
    prompts = {}
    for key, path in manifests.items():
        rows = records(path)
        ids = {r["id"] for r in rows}
        if len(rows) != splits[key][1] or len(ids) != len(rows):
            raise ValueError(f"{path}: expected {splits[key][1]} unique rows, got {len(rows)} rows/{len(ids)} IDs")
        audio_digest = hashlib.sha256()
        for row in sorted(rows, key=lambda r: r["id"]):
            if not row["text"].strip() or not math.isfinite(row["duration"]) or row["duration"] <= 0:
                raise ValueError(f"{path}: invalid duration or transcript for {row['id']}")
            if key != "test" and not (root / row["audio"]).is_file():
                raise ValueError(f"Missing audio for {row['id']}: {row['audio']}")
            if key != "test":
                audio_digest.update(row["id"].encode() + b"\0")
                audio_digest.update(bytes.fromhex(sha256(root / row["audio"])))
        if key in SPLIT_SPEAKERS:
            if {r["speaker_id"] for r in rows} != set(SPLIT_SPEAKERS[key]):
                raise ValueError(f"{path}: incorrect canonical speaker assignment")
            if any(r["id"] != f"{r['speaker_id']}_{Path(r['audio']).stem}" for r in rows):
                raise ValueError(f"{path}: speaker/recording mismatch")
            prompts[key] = {r["id"].split("_", 1)[1] for r in rows}
        if key in ("val", "test", "ls_dev"):
            name = "l2_" + key if key != "ls_dev" else key
            ref_file = root / "results" / "baseline_whisper-small" / f"{name}.hyp.jsonl"
            ref = {r["id"]: r["ref"] for r in records(ref_file)}
            if {r["id"]: r["text"] for r in rows} != ref:
                raise ValueError(f"{path}: IDs or transcripts differ from {ref_file}")
        evidence[key] = {"utterances": len(rows), "manifest_sha256": sha256(path),
                         "id_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()}
        if key != "test":
            evidence[key]["audio_sha256_by_sorted_id"] = audio_digest.hexdigest()
    if any(prompts[a] & prompts[b] for a, b in itertools.combinations(prompts, 2)):
        raise ValueError("L2 prompts overlap across train, validation, and test")
    return evidence


def select(rows, family, budget, sources):
    eligible = [r for r in rows if tuple(r["scales"]) in family
                and all(r["degradation_pp"][s] <= budget + 1e-10 for s in sources)]
    if not eligible:
        raise ValueError("The zero gate must be eligible; check baseline parity")
    return min(eligible, key=lambda r: (r["wer_percent"][TARGET],
               max(r["degradation_pp"].values()), sum(v*v for v in r["scales"])))


@contextmanager
def run_lock(out):
    # OS releases the advisory lock even if training is killed.
    lock = (out / ".pilot.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if not lock.tell():
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        lock.close()


def run(command):
    args = list(map(str, command))
    print("Running", subprocess.list2cmdline(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def require_model(path):
    path = path.resolve()
    files = model_files(path)
    config = read_json(path / "config.json")
    if (config["model_type"], config["d_model"], config["encoder_layers"], config["decoder_layers"]) != ("whisper", 768, 12, 12):
        raise ValueError("Expected Whisper-small with model width 768 and 12 layers per stack")
    return {p.relative_to(path).as_posix(): sha256(p) for p in files}


def train(out, args, provenance):
    accepted = out / "checkpoint.json"
    if accepted.exists():
        stamp = read_json(accepted)
        ckpt = out / stamp["attempt"] / "best"
        if not stamp["hashes"] or any(sha256(ckpt / name) != digest for name, digest in stamp["hashes"].items()):
            raise ValueError("Selected adapter changed since training")
        return ckpt
    # The upstream trainer saves adapters without optimizer state. Keep interrupted attempts
    # for inspection and restart deterministically in a fresh directory on the next invocation.
    prior = sorted(out.glob("train-attempt-*"))
    attempt = prior[-1] if prior and (prior[-1] / "train_summary.json").is_file() else None
    if attempt is None:
        attempt = out / f"train-attempt-{len(prior) + 1:04d}"
        run([sys.executable, "scripts/train_lora.py", "--out_dir", attempt,
             "--model", args.model, *provenance["train_args"]])
    summary = read_json(attempt / "train_summary.json")
    if not (0 < summary["best_step"] <= summary["steps_run"]):
        raise ValueError(f"Training selected step {summary['best_step']}; keep {attempt} for diagnosis. No gate sweep run.")
    if summary["trainable_params"] != 7077888 or summary["train_utts"] != 9411:
        raise ValueError("Trained parameter count or target corpus size differs from the pilot")
    ckpt = attempt / "best"
    if not (ckpt / "adapter_model.safetensors").is_file():
        raise ValueError(f"Missing unmerged tensor file in {ckpt}")
    hashes = {n: sha256(ckpt / n) for n in ("adapter_config.json", "adapter_model.safetensors")}
    write_json(accepted, {"attempt": attempt.name, "best_step": summary["best_step"], "hashes": hashes})
    return ckpt


def evaluate(out, args, datasets, gates=None, ckpt=None, baseline=None):
    cmd = [sys.executable, "scripts/eval_whisper.py", "--model", args.model,
           "--output-dir", out, "--datasets", *datasets, "--device", "cuda",
           "--dtype", "float16", "--batch-size", str(args.eval_batch_size), "--offline"]
    if gates is not None:
        cmd.extend(["--adapter", ckpt, "--attention-scales", *map(str, gates), "--baseline-summary", baseline])
        if gates == (1, 1, 1):
            cmd.append("--verify-attention-gates")
    if (out / "run_config.json").exists():
        cmd.append("--resume")
    run(cmd)
    summary = read_json(out / "summary.json")
    if summary["status"] != "complete":
        raise ValueError(f"Incomplete decode: {out}")
    protocol = summary["protocol"]
    if protocol["model_sha256"] != args.model_hashes:
        raise ValueError(f"Evaluator model differs from the pinned training model at {out}")
    if gates is not None and protocol.get("attention_scales") != list(gates):
        raise ValueError(f"Evaluator recorded unexpected attention scales at {out}")
    if gates == (1, 1, 1) and not summary.get("attention_gate_verification"):
        raise ValueError("Missing all-one gate logit verification")
    scores = {}
    for name in datasets:
        item = summary["datasets"][name]
        manifest = protocol["manifests"][name]
        if manifest["sha256"] != args.manifest_hashes[name]:
            raise ValueError(f"Evaluator used a different {name} manifest")
        size = manifest["selected_utterances"]
        score = item["wer_percent"]
        if item["utterances"] != size or not math.isfinite(score) or score < 0:
            raise ValueError(f"Incomplete or invalid {name} evaluation at {out}")
        scores[name] = score
    return scores


def write_report(path, result, sources, seed):
    """Render only a completed development sweep. Each plotted position is one gate tuple."""
    base = result["baseline_wer_percent"]
    rows = result["candidates"]
    if result.get("status") != "complete" or {tuple(r["scales"]) for r in rows} != set(GLOBAL + GROUPED):
        raise ValueError("The trade-off report requires all eleven completed candidates")
    budget = result["primary_budget_pp"]
    winners = result["selection"][str(budget)]
    points = [(max(row["degradation_pp"].values()), base[TARGET] - row["wer_percent"][TARGET])
              for row in rows]

    def bounds(values):
        low, high = min(values), max(values)
        margin = max((high - low) * .08, .05)
        return low - margin, high + margin

    xmin, xmax = bounds([0, budget, *(x for x, _ in points)])
    ymin, ymax = bounds([0, *(y for _, y in points)])
    def xpixel(x):
        return 85 + 560 * (x - xmin) / (xmax - xmin)
    def ypixel(y):
        return 235 - 195 * (y - ymin) / (ymax - ymin)

    html = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Whisper pilot results</title>',
            '<style>body{font:16px system-ui;max-width:850px;margin:40px auto;color:#172033;padding:0 16px}'
            'table{border-collapse:collapse}th,td{padding:.5em;text-align:right;border-bottom:1px solid #ccc}'
            'th:first-child,td:first-child{text-align:left}svg{max-width:100%;height:auto}svg text{font:13px system-ui}</style>',
            f'<h1>Whisper attention-scale pilot</h1><p>{result["protocol"]}. Seed {seed}. All values are development measurements.</p>',
            '<h2>Target gain and source retention</h2>',
            '<svg viewBox="0 0 700 295" width="700" role="img" aria-label="Target WER gain against worst source degradation">'
            '<rect x="85" y="40" width="560" height="195" fill="#f6f7fa"/>']
    for step in range(5):
        x = xmin + (xmax - xmin) * step / 4
        y = ymin + (ymax - ymin) * step / 4
        px, py = xpixel(x), ypixel(y)
        html.extend([f'<line x1="{px}" x2="{px}" y1="40" y2="235" stroke="#d7dee9"/>',
                     f'<line x1="85" x2="645" y1="{py}" y2="{py}" stroke="#d7dee9"/>',
                     f'<text x="{px}" y="257" text-anchor="middle">{x:.2f}</text>',
                     f'<text x="75" y="{py+4}" text-anchor="end">{y:.2f}</text>'])
    xb = xpixel(budget)
    html.extend([f'<path d="M{xb},40 V235" stroke="#444" stroke-dasharray="4 3"/>',
                 f'<text x="{xb}" y="27" text-anchor="middle">Budget {budget:g} pp</text>',
                 '<text x="365" y="285" text-anchor="middle">Worst source WER degradation (pp)</text>',
                 '<text transform="translate(22 140) rotate(-90)" text-anchor="middle">L2 WER gain (pp)</text>'])
    for (x,y), row in zip(points, rows):
        px, py = xpixel(x), ypixel(y)
        gates = tuple(row["scales"])
        label = f'{gates} · L2 gain {y:.3f} pp · worst source degradation {x:.3f} pp'
        if gates in GLOBAL and gates in GROUPED:
            mark = f'<rect x="{px-4}" y="{py-4}" width="8" height="8" fill="#414a57"/>'
        elif gates in GLOBAL:
            mark = f'<circle cx="{px}" cy="{py}" r="5" fill="#2766a1"/>'
        else:
            mark = f'<path d="M{px},{py-6} l6,6 -6,6 -6,-6 z" fill="#a54926"/>'
        html.append(f'<g><title>{label}</title>{mark}</g>')
    html += ['</svg><p>Blue circles show global scales, orange diamonds show grouped scales, and gray squares belong to both.</p>',
             '<h2>Policies selected at the primary budget</h2><table><thead><tr><th>Policy</th><th>Scales</th><th>L2 val WER (%)</th>']
    for s in sources:
        html.append(f'<th>{s.replace("libri_", "LS ").replace("_", "-")} degradation (pp)</th>')
    html.append('</tr></thead><tbody>')
    for family, row in winners.items():
        html.append(f'<tr><td>{family.title()}</td><td>{tuple(row["scales"])}</td><td>{row["wer_percent"][TARGET]:.3f}</td>')
        for s in sources:
            html.append(f'<td>{row["degradation_pp"][s]:+.3f}</td>')
        html.append('</tr>')
    html.append('</tbody></table></html>')
    temp = path.with_suffix(".tmp")
    temp.write_text("\n".join(html) + "\n", encoding="utf-8")
    temp.replace(path)



def execute(args):
    data = verify_data(ROOT, args.clean_only)
    args.model = resolve_model(args.model, offline=args.offline)
    model = require_model(args.model)
    if args.check:
        print(json.dumps({"manifests": data, "model_sha256": model}, indent=2))
        return
    args.model = args.model.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = [CLEAN] if args.clean_only else [CLEAN, OTHER]
    datasets = [TARGET, *sources]
    args.model_hashes = model
    data_keys = {TARGET: "val", CLEAN: "ls_dev", OTHER: "ls_other"}
    args.manifest_hashes = {s: data[data_keys[s]]["manifest_sha256"] for s in datasets}
    train_args = ["--lora_scope","both","--target_modules","q_proj","k_proj","v_proj","out_proj",
                  "--rank","32","--alpha","64","--lora_dropout","0.05","--lr","2e-5","--spec_augment",
                  "--epochs","3","--batch_size",str(args.microbatch),"--grad_accum",str(16 // args.microbatch),
                  "--warmup_steps","100","--eval_every","100","--patience","6","--seed",str(args.seed),
                  "--src_dev_samples","300","--eval_batch_size",str(args.eval_batch_size),
                  "--num_workers",str(args.num_workers),"--backup_dir",""]
    scripts = ["train_lora.py", "asr_common.py", "eval_whisper.py", "model_snapshot.py", "run_joint_pilot.py"]
    if (ROOT / "scripts/attention_gates.py").is_file():
        scripts.append("attention_gates.py")
    provenance = {"seed": args.seed, "clean_only": args.clean_only, "manifests": data,
                  "model_sha256": model, "train_args": train_args,
                  "script_sha256": {n: sha256(ROOT / "scripts" / n) for n in scripts}}
    with run_lock(out):
        spec = out / "pilot_config.json"
        if spec.exists() and read_json(spec) != provenance:
            raise ValueError(f"Inputs, training settings or code changed. Use a fresh --out directory: {out}")
        if not spec.exists():
            if any(p.name != ".pilot.lock" for p in out.iterdir()):
                raise ValueError("Output directory already has unrelated files")
            write_json(spec, provenance)
        baseline_dir = out / "base"
        base = evaluate(baseline_dir, args, datasets)
        ckpt = train(out, args, provenance)
        rows = []
        for gates in dict.fromkeys(((1,1,1), (0,0,0), *GLOBAL, *GROUPED)):
            dest = out / ("gates-" + "_".join(f"{v:g}" for v in gates))
            scores = evaluate(dest, args, datasets, gates, ckpt, baseline_dir / "summary.json")
            if gates == (0,0,0):
                for name in datasets:
                    filename = name + ".predictions.jsonl"
                    def predictions(directory):
                        return {r["id"]: r["hypothesis_normalized"] for r in records(directory / filename)}
                    if predictions(dest) != predictions(baseline_dir):
                        raise ValueError(f"Zero gate and base hypotheses differ on {name}; check merge/decoding")
            rows.append({"scales":list(gates), "wer_percent":scores,
                         "degradation_pp":{s:scores[s]-base[s] for s in sources}})
        selection = {str(b): {name:select(rows, family, b, sources) for name, family in
                     (("global", GLOBAL), ("grouped", GROUPED))} for b in BUDGETS}
        result = {"protocol":"clean-only pilot" if args.clean_only else "clean and other development",
                  "primary_budget_pp": .25, "baseline_wer_percent": base, "candidates":rows,
                  "selection":selection, "status":"complete"}
        write_report(out / "pilot_report.html", result, sources, args.seed)
        write_json(out / "pilot_results.json", result)
        print(json.dumps(selection["0.25"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    local_model = ROOT / "models/whisper-small"
    parser.add_argument("--model", default=str(local_model) if local_model.is_dir() else "openai/whisper-small",
                        help="A local or Hugging Face Whisper-small model")
    parser.add_argument("--offline", action="store_true", help="Resolve the model from local files or cache only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=18781)
    parser.add_argument("--clean-only", action="store_true", help="Select under dev-clean only (pilot)")
    parser.add_argument("--check", action="store_true", help="Validate manifests, audio paths and model without training")
    parser.add_argument("--microbatch", choices=(1,2,4,8,16), type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 4)
    args = parser.parse_args()
    if args.num_workers < 0 or args.eval_batch_size < 1:
        parser.error("Invalid worker count or evaluation batch size")
    mode = "clean-only" if args.clean_only else "clean-other"
    if args.out is None:
        args.out = ROOT / "runs" / f"joint-pilot-{args.seed}-{mode}"
    try:
        execute(args)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Pilot stopped: {error}\n")


if __name__ == "__main__":
    main()

