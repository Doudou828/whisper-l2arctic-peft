"""Publish the twelve matched data-efficiency fits once decoding has finished."""
from pathlib import Path
import csv
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs/data_efficiency_18781"
LABELS = {"sft":"Full fine-tuning","lora":"Joint LoRA","bottleneck":"Encoder bottleneck","prompt":"Decoder soft prompt"}
SPLITS = {"dev":("l2_val_dual","libri_dev_clean","libri_dev_other"),
          "test":("l2_test_dual","libri_test_clean","libri_test_other")}


def load(name):
    return json.loads((OUT/name).read_text())


def main():
    results = load("data_efficiency_results.json")
    if results["status"]!="complete" or len(results["measurements"])!=12:
        raise SystemExit("The data-efficiency grid is still decoding.")
    subprocess.run([ROOT/".adapter-venv/bin/python", ROOT/"scripts/verify_data_efficiency.py"], cwd=ROOT, check=True)
    baselines = {p:load(f"{p}_base/summary.json") for p in SPLITS}
    nested = json.loads((ROOT/"data/followup_18781/protocol.json").read_text())["manifests"]
    entries = []
    for case in results["measurements"]:
        pct, method = case["fraction_percent"], case["method"]
        rec={"fraction_percent":pct, "training_recordings":nested[f"train_{pct:03d}"]["count"],
             "training_unique_hours":nested[f"train_{pct:03d}"]["audio_hours"],"method":LABELS[method],
             "effective_batch":16, "updates":case["fit"]["updates"],
             "trainable_parameters":case["fit"]["trainable_parameters"],
             "best_update":case["fit"]["best_step"], "best_epoch":case["fit"]["best_epoch"],
             "fit_updates_seconds":case["fit"]["trainer_seconds"],"peak_fit_allocation_gib":case["fit"]["peak_allocation_gib"]}
        fit=ROOT/case["fit"]["path"]
        summary=json.loads((fit/"train_summary.json").read_text())
        ops=[json.loads(line) for line in (fit/"log.jsonl").read_text().splitlines()]
        rec["fit_validation_seconds"]=summary.get("validation_seconds",sum(x.get("eval_sec",0) for x in ops))
        if method in ("sft","prompt"):
            rec["target_presentations"]=sum(x["examples"] for x in ops if x.get("event")=="train")
            ptr=fit/'best/current.json'
            best=(ptr.parent/json.loads(ptr.read_text())["snapshot"]).resolve()
        else:
            rec["target_presentations"]=summary.get("target_presentations",16*rec["updates"])
            best=fit/"best"
        rec["weights_bytes"]=sum(p.stat().st_size for p in best.iterdir() if p.suffix in (".safetensors",".bin"))
        for portion,sets in SPLITS.items():
            rec[f"{portion}_eligible"]=case[portion]["eligible"]
            for split in sets:
                rec[f"{split}_wer_percent"]=case[portion]["wer_percent"][split]
                rec[f"{split}_delta_pp"]=case[portion]["delta_pp"][split]
            rec[f"{portion}_decoding_seconds"]=case[portion]["decoding_seconds"]
        entries.append(rec)
    with (OUT/"data_efficiency.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(entries)
    lines=["# Training data and method ranking","",
           "Each method starts from Whisper-small at each data fraction. All models use the same nested speaker-stratified recordings, held-out speakers, word normalizer and greedy decoder. Scores are corpus WER percentages. The source budget permits an increase of 0.25 percentage points on each of the clean and other development sets. A lower target WER determines the rank within this budget.","",
           "| Training data | Recordings | Hours | Development ranking by L2 WER | Meets both source budgets, in order |",
           "|---|---:|---:|---|---|"]
    for pct in (10,30,100):
        selection=results["development_selection"][str(pct)]
        group=nested[f"train_{pct:03d}"]
        lines.append(f"| {pct}% | {group['count']:,} | {group['audio_hours']:.3f} | "+
                     " → ".join(LABELS[x] for x in selection["all_methods_ranked_by_L2_dev"])+" | "+
                     (", ".join(LABELS[x] for x in selection["budget_eligible_rank"]) or "None")+" |")
    raw=[LABELS[results["development_selection"][str(f)]["all_methods_ranked_by_L2_dev"][0]] for f in (10,30,100)]
    winners=[results["development_selection"][str(f)]["selected"] for f in (10,30,100)]
    if winners[0] and len(set(winners))==1:
        lines.extend(["",f"By L2 development WER, the leaders were {raw[0]} (10%), {raw[1]} (30%) and {raw[2]} (100%). {LABELS[winners[0]]} ranked first among methods within both development source budgets at every fraction."])
    lines.extend(["","| Selected by development | Held-out L2 WER | LS test-clean change (pp) | LS test-other change (pp) | Within both test budgets |",
                  "|---|---:|---:|---:|---|"])
    for f,m in zip((10,30,100),winners):
        if not m:
            lines.append(f"| {f}%: no eligible method | — | — | — | — |")
            continue
        win=next(r for r in entries if r["fraction_percent"]==f and r["method"]==LABELS[m])
        lines.append(f"| {f}% {LABELS[m]} | {win['l2_test_dual_wer_percent']:.3f} | {win['libri_test_clean_delta_pp']:+.3f} | {win['libri_test_other_delta_pp']:+.3f} | {'Yes' if win['test_eligible'] else 'No'} |")
    for portion,sets in SPLITS.items():
        lines.extend(["", "## "+("Development performance" if portion=="dev" else "Held-out performance"),"",
                      "| Training data | Method | L2 WER | LS clean WER | LS other WER | Clean change (pp) | Other change (pp) |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        base=baselines[portion]["datasets"]
        lines.append("| — | Whisper-small | "+" | ".join(f"{base[x]['wer_percent']:.3f}" for x in sets)+" | 0.000 | 0.000 |")
        for row in entries:
            vals=[row[f"{s}_wer_percent"] for s in sets]
            diffs=[row[f"{s}_delta_pp"] for s in sets[1:]]
            lines.append(f"| {row['fraction_percent']}% | {row['method']} | "+
                         " | ".join(f"{v:.3f}" for v in vals)+" | "+" | ".join(f"{d:+.3f}" for d in diffs)+" |")
    subprocess.run([ROOT/".adapter-venv/bin/python", ROOT/"scripts/data_efficiency_caps.py"], cwd=ROOT, check=True)
    cap=load("generation_cap_diagnostic.json")["datasets"]
    cc,co=[cap[s] for s in ("libri_test_clean","libri_test_other")]
    lines.extend(["",f"The 10% decoder prompt produced a small number of very long outputs. On LS test-clean, {cc['prompt_cap_warnings']} recordings reached the 424-token cap and accounted for {cc['signed_excess_on_prompt_cap_flagged']:,} of {cc['net_extra_errors']:,} extra word errors relative to the base. On test-other, {co['prompt_cap_warnings']} cap-flagged recordings accounted for {co['signed_excess_on_prompt_cap_flagged']:,} of {co['net_extra_errors']:,} extra errors. All recordings contribute to corpus WER. [Per-recording counts and prediction hashes](generation_cap_diagnostic.json)"])
    lines.extend(["","## Change in the full fine-tuning and LoRA ranking","",
                  "A positive gap means full fine-tuning made more word errors than joint LoRA. Intervals use 5,000 paired bootstrap resamples of entire ARCTIC prompts, with the same sampled prompts across all model and data-fraction comparisons. They describe uncertainty within these held-out speakers and this training seed.","",
                  "| Corpus | Gap at 10% (pp) | Gap at 30% (pp) | Gap at 100% (pp) | Change from 10% to 100% (pp) |",
                  "|---|---:|---:|---:|---:|"])
    for portion in SPLITS:
        subprocess.run([ROOT/".adapter-venv/bin/python", ROOT/"scripts/data_amount_interaction.py", portion], cwd=ROOT, check=True)
        effect=load(f"data_amount_interaction_{portion}.json")
        points=[effect["sft_minus_joint_lora_wer_pp"][str(f)] for f in (10,30,100)]+[effect["change_in_gap_100_minus_10"]]
        values=[f"{point['observed_pp']:+.3f} ({point['paired_ci95_pp'][0]:+.3f}, {point['paired_ci95_pp'][1]:+.3f})" for point in points]
        lines.append("| "+("Development" if portion=="dev" else "Held-out")+" | "+" | ".join(values)+" |")
    lines.extend(["","## Compute","",
                  "| Training data | Method | Updates | Target presentations | Trainable parameters | Weights (MiB) | Fit updates (min) | Peak allocation (GiB) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for r in entries:
        lines.append(f"| {r['fraction_percent']}% | {r['method']} | {r['updates']:,} | {r['target_presentations']:,} | "
                     f"{r['trainable_parameters']:,} | {r['weights_bytes'] / 1024**2:.2f} | {r['fit_updates_seconds']/60:.1f} | "
                     f"{r['peak_fit_allocation_gib']:.2f} |")
    lines.extend(["",
                  "The LoRA arm uses the pilot's unscaled rank-32 joint attention adapter. The bottleneck arm trains width-64 encoder adapters, the decoder prompt has 20 virtual tokens, and full fine-tuning updates the entire backbone. All final decodes use CUDA FP16, batch size 32, and a 424-token generation cap. Parameter counts, weight size, decoding time, optimizer updates and data exposure are tabulated in the CSV. CUDA memory figures use PyTorch allocated bytes. These rankings describe one training seed and fixed held-out speakers."])
    subprocess.run([ROOT/".adapter-venv/bin/python", ROOT/"scripts/plot_data_efficiency.py"], cwd=ROOT, check=True)
    lines.insert(3, "![Development and held-out WER changes by target data fraction](data_efficiency.png)")
    lines.insert(3, "")
    (OUT/"data_efficiency_report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()

