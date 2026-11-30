"""Score the four-method pooled and sequential ranking experiment on matched recordings."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sequential-method-ranking-18781"
METHODS = ("lora", "sft", "adapter", "prompt")
STAGES = (1, 2, 3)
GROUPS = (("Arabic", "Hindi"), ("Korean", "Mandarin"), ("Spanish", "Vietnamese"))
TARGETS = {"dev": ("l2_val_dual", "val_dual", 1007), "test": ("l2_test_dual", "test_dual", 1011)}
SOURCES = {"dev": (("libri_dev_clean", "librispeech_dev_clean", 2703), ("libri_dev_other", "librispeech_dev_other", 2864)),
           "test": (("libri_test_clean", "librispeech_test_clean", 2620), ("libri_test_other", "librispeech_test_other", 2939))}
DRAW_SEED = 18781
DRAWS = 5000
BUDGET = 0.25
BASE = ("base", 0, "base")
DECODE_FIELDS = ("device", "dtype", "normalizer", "num_beams", "max_new_tokens", "batch_size", "max_samples", "decode_policy", "seed", "model_sha256")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_index(path):
    index = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["id"]
            require(key not in index, f"Duplicate recording {key} in {path}")
            index[key] = row
    return index


def prediction_folders(registry, split):
    require(set(registry["pooled"]) == set(METHODS) == set(registry["sequential"]), "Expected exactly four adaptation method keys")
    dirs = {BASE: ROOT / registry["base"][split]}
    for method in METHODS:
        dirs["pooled", 0, method] = ROOT / registry["pooled"][method][split]
        require(set(registry["sequential"][method]) == {str(x) for x in STAGES}, f"Missing or unexpected stage for {method}")
        for stage in STAGES:
            dirs["sequential", stage, method] = ROOT / registry["sequential"][method][str(stage)][split]
    return dirs


@dataclass
class Corpus:
    ids: list
    truth: dict
    words: np.ndarray
    errors: dict
    cluster_labels: list
    manifest_sha256: str
    prediction_sha256: dict


def load_corpus(split, spec, dirs, summaries):
    name, stem, expected_count = spec
    manifest = ROOT / "data" / f"manifest_{stem}.jsonl"
    truth = read_index(manifest)
    ids = sorted(truth)
    require(len(ids) == expected_count, f"{name}: expected {expected_count} unique recordings")
    manifest_hash = sha(manifest)
    base_protocol = summaries[BASE]["protocol"]
    require(base_protocol["max_new_tokens"] == 424 and base_protocol["num_beams"] == 1 and
            base_protocol["dtype"] == "float16" and base_protocol["normalizer"] == "english" and
            base_protocol["batch_size"] == 32 and base_protocol["device"] == "cuda" and base_protocol["max_samples"] is None,
            f"Unexpected matched protocol for {name}")
    normalized = {}
    words = np.zeros(len(ids), dtype=np.int64)
    errors, files = {}, {}
    for condition, folder in dirs.items():
        summary = summaries[condition]
        require(summary["status"] == "complete" and name in summary["datasets"], f"Incomplete {name} in {folder}")
        protocol = summary["protocol"]
        require(all(protocol[k] == base_protocol[k] for k in DECODE_FIELDS), f"Decode settings differ at {folder}")
        require(protocol["manifests"][name] == base_protocol["manifests"][name] and
                protocol["manifests"][name]["sha256"] == manifest_hash, f"Manifest mismatch at {folder}/{name}")
        predfile = folder / f"{name}.predictions.jsonl"
        index = read_index(predfile)
        require(index.keys() == truth.keys(), f"Recording cohort differs at {predfile}")
        values = np.empty(len(ids), dtype=np.int64)
        for i, key in enumerate(ids):
            row = index[key]
            source = truth[key]
            require(row["reference"] == source["text"] and row["audio"] == source["audio"] and
                    str(row["speaker_id"]) == str(source["speaker_id"]) and row.get("accent") == source.get("accent"),
                    f"Source or speaker mismatch: {key} at {predfile}")
            h, s, d, ins = (row[k] for k in ("hits", "substitutions", "deletions", "insertions"))
            n = h+s+d
            if condition == BASE:
                normalized[key] = row["reference_normalized"]
                words[i] = n
            require(min(h,s,d,ins) >= 0 and normalized[key] == row["reference_normalized"] and
                    n == words[i] == len(normalized[key].split()), f"Word/reference mismatch: {key} at {predfile}")
            values[i] = s+d+ins
        metric = summary["datasets"][name]
        require(metric["reference_words"] == words.sum() and metric["utterances"] == len(ids) and
                math.isclose(metric["wer_percent"], 100*values.sum()/words.sum(), rel_tol=0, abs_tol=1e-9),
                f"Independent WER reconstruction failed: {predfile}")
        errors[condition] = values
        files[condition] = sha(predfile)
    labels = [key.split("_",1)[1] if name == TARGETS[split][0] else str(truth[key]["speaker_id"]) for key in ids]
    return Corpus(ids, truth, words, errors, labels, manifest_hash, files)


def accent_masks(corpus, split):
    masks = {}
    for i, accents in enumerate(GROUPS, 1):
        fname = f"stage{i}_{'val' if split == 'dev' else 'test'}.jsonl"
        members = set(read_index(ROOT / "data/followup_18781" / fname))
        expected = {key for key in corpus.ids if corpus.truth[key]["accent"] in accents}
        require(expected == members, f"Accent-group assignment differs for {fname}")
        masks[i] = np.asarray([key in members for key in corpus.ids])
    require(np.all(np.sum(list(masks.values()), axis=0) == 1), "Accent groups must partition the target set")
    return masks


def measure(corpus, condition, mask=slice(None)):
    err = corpus.errors[condition][mask]
    n = int(corpus.words[mask].sum())
    return {"recordings": len(err), "reference_words": n, "word_errors": int(err.sum()), "wer_percent": float(100*err.sum()/n)}


def rank_rows(rows):
    # Matches the 100% grid's tie break, with bottleneck called adapter here.
    return sorted(rows, key=lambda r:(r["l2_wer_percent"], max(r["ls_clean_minus_base_pp"],r["ls_other_minus_base_pp"]), r["method"]))


def score_trajectory(split, target, clean, other, masks):
    scores, groups, ranks = [], [], {}
    base_t = measure(target, BASE)["wer_percent"]
    base_c = measure(clean, BASE)["wer_percent"]
    base_o = measure(other, BASE)["wer_percent"]
    learned = {}
    for condition in target.errors:
        regime, stage, method = condition
        key = {"split": split, "regime": regime, "stage": stage, "method": method}
        t,c,o = (measure(corpus, condition) for corpus in (target,clean,other))
        d_clean, d_other = c["wer_percent"]-base_c, o["wer_percent"]-base_o
        score = {**key, "l2_recordings": t["recordings"], "l2_reference_words": t["reference_words"],
                 "l2_word_errors": t["word_errors"], "l2_wer_percent": t["wer_percent"], "l2_gain_from_base_pp": base_t-t["wer_percent"],
                 "ls_clean_recordings": c["recordings"], "ls_clean_reference_words": c["reference_words"], "ls_clean_word_errors": c["word_errors"],
                 "ls_clean_wer_percent": c["wer_percent"], "ls_clean_minus_base_pp": d_clean, "ls_clean_overrun_pp": max(0., d_clean-BUDGET),
                 "ls_other_recordings": o["recordings"], "ls_other_reference_words": o["reference_words"], "ls_other_word_errors": o["word_errors"],
                 "ls_other_wer_percent": o["wer_percent"], "ls_other_minus_base_pp": d_other, "ls_other_overrun_pp": max(0., d_other-BUDGET),
                 "eligible_on_this_split": max(d_clean,d_other) <= BUDGET+1e-10, "mean_previous_group_forgetting_pp": None}
        forget = []
        for gi,mask in masks.items():
            m = measure(target, condition, mask)
            prior = delta = None
            if regime == "sequential" and gi == stage:
                learned[method,gi] = m["wer_percent"]
            if regime == "sequential" and gi < stage:
                prior = learned[method,gi]
                delta = m["wer_percent"] - prior
                forget.append(delta)
            groups.append({**key, "accent_group": gi, "accents": " + ".join(GROUPS[gi-1]), **m,
                           "wer_at_learning_percent": m["wer_percent"] if regime == "sequential" and gi == stage else prior,
                           "previous_group_forgetting_pp": delta})
        if forget: score["mean_previous_group_forgetting_pp"] = sum(forget)/len(forget)
        scores.append(score)
    for stage, label in [(0,"pooled_100"),(1,"stage_1"),(2,"stage_2"),(3,"stage_3")]:
        regime = "pooled" if stage == 0 else "sequential"
        rows = rank_rows([r for r in scores if r["regime"] == regime and r["stage"] == stage])
        qualified = [r for r in rows if r["eligible_on_this_split"]]
        ranks[label] = {"rank_by_l2": [r["method"] for r in rows], "rank_within_both_source_budgets": [r["method"] for r in qualified],
                        "best_all": rows[0]["method"], "best_eligible": qualified[0]["method"] if qualified else None}
        for i,row in enumerate(rows,1):
            row["all_rank_on_this_split"] = i
            row["eligible_rank_on_this_split"] = qualified.index(row)+1 if row in qualified else None
    for r in scores:
        r.setdefault("all_rank_on_this_split",None)
        r.setdefault("eligible_rank_on_this_split",None)
    return scores, groups, ranks


def pair_results(corpus, split, name):
    units, inverse = np.unique(corpus.cluster_labels, return_inverse=True)
    n_clusters=len(units)
    cluster_words = np.bincount(inverse, weights=corpus.words, minlength=n_clusters).astype(np.int64)
    draws = np.random.default_rng(DRAW_SEED).integers(0, n_clusters, (DRAWS,n_clusters))
    draw_words = cluster_words[draws].sum(axis=1)
    errors = {key: np.bincount(inverse,weights=v,minlength=n_clusters).astype(np.int64) for key,v in corpus.errors.items()
              if key[0]=="pooled" or key[:2]==("sequential",3)}
    n=int(cluster_words.sum())
    rows=[]
    def add(label, a, b, diff):
        estimate = float(100*diff.sum()/n)
        sampled = 100*diff[draws].sum(axis=1)/draw_words
        lo,hi = (float(x) for x in np.percentile(sampled,(2.5,97.5)))
        row={"split":split,"dataset":name,"method_a":a,"method_b":b,"contrast":label,"recordings":len(corpus.ids),"reference_words":n,
             "word_error_difference":int(diff.sum()),"difference_pp":estimate,"ci95_low_pp":lo,"ci95_high_pp":hi,
             "cluster_unit":"prompt" if name.startswith("l2_") else "speaker","clusters":n_clusters,"draws":DRAWS,
             "pointwise_interval_excludes_zero":lo>0 or hi<0}
        rows.append(row)
        return row
    for a,b in combinations(METHODS,2):
        p = errors["pooled",0,a]-errors["pooled",0,b]
        s = errors["sequential",3,a]-errors["sequential",3,b]
        add("pooled_a_minus_b",a,b,p)
        add("sequential_stage3_a_minus_b",a,b,s)
        add("sequential_gap_minus_pooled_gap",a,b,s-p)
    for a in METHODS:
        add("method_sequential_stage3_minus_pooled",a,"",errors["sequential",3,a]-errors["pooled",0,a])
    return rows


def rank_comparison(rankings, contrasts):
    result = {}
    for split,r in rankings.items():
        pairwise = {(x["method_a"],x["method_b"],x["contrast"]):x for x in contrasts if x["split"]==split and x["dataset"]==TARGETS[split][0]}
        changes = []
        for a,b in combinations(METHODS,2):
            p = pairwise[a,b,"pooled_a_minus_b"]
            s = pairwise[a,b,"sequential_stage3_a_minus_b"]
            shift = pairwise[a,b,"sequential_gap_minus_pooled_gap"]
            ep, es = p["word_error_difference"], s["word_error_difference"]
            switched = ep*es < 0
            changes.append({"method_a":a,"method_b":b,"strict_wer_order_reversed":switched,"exact_tie_in_pooled":ep==0,
                            "exact_tie_in_sequential":es==0,"gap_shift_pp":shift["difference_pp"],
                            "gap_shift_ci95_pp":[shift["ci95_low_pp"],shift["ci95_high_pp"]],
                            "gap_shift_pointwise_ci_excludes_zero":shift["pointwise_interval_excludes_zero"],
                            "both_regime_gap_intervals_exclude_zero_in_opposite_directions":bool(
                                switched and p["pointwise_interval_excludes_zero"] and s["pointwise_interval_excludes_zero"])})
        result[split]={"all_rank_changed":r["pooled_100"]["rank_by_l2"]!=r["stage_3"]["rank_by_l2"],
                       "eligible_order_or_membership_changed":r["pooled_100"]["rank_within_both_source_budgets"]!=r["stage_3"]["rank_within_both_source_budgets"],
                       "strict_reversal_count":sum(c["strict_wer_order_reversed"] for c in changes),"target_pairs":changes}
    return result


def pooled_base_option(scores, sequential_ranks):
    by_key={(r["split"],r["regime"],r["method"]):r for r in scores if r["regime"] in ("base","pooled")}
    base_dev=by_key["dev","base","base"]
    choices={}
    for method in METHODS:
        r=by_key["dev","pooled",method]
        choices[method]="base" if base_dev["l2_word_errors"] <= r["l2_word_errors"] else "pooled_checkpoint"
    ranked, rows = {}, []
    for split in ("dev","test"):
        arm=[]
        for method in METHODS:
            choice=choices[method]
            original=by_key[split,"base","base"] if choice=="base" else by_key[split,"pooled",method]
            arm.append({**original,"regime":"pooled_with_unadapted_option","stage":0,"method":method,
                        "selected_on_l2_development":choice})
        ordered=rank_rows(arm)
        eligible=[r for r in ordered if r["eligible_on_this_split"]]
        for i,r in enumerate(ordered,1):
            r["all_rank_on_this_split"]=i
            r["eligible_rank_on_this_split"]=eligible.index(r)+1 if r in eligible else None
        ranked[split]={"rank_by_l2":[r["method"] for r in ordered],
                       "rank_within_both_source_budgets":[r["method"] for r in eligible],
                       "best_eligible":eligible[0]["method"] if eligible else None}
        rows.extend(ordered)
    winner=ranked["dev"]["best_eligible"]
    heldout=next((r for r in rows if r["split"]=="test" and r["method"]==winner),None)
    for split,result in ranked.items():
        result["all_rank_differs_from_sequential_final"]=result["rank_by_l2"]!=sequential_ranks[split]["stage_3"]["rank_by_l2"]
        result["eligible_rank_differs_from_sequential_final"]=result["rank_within_both_source_budgets"]!=sequential_ranks[split]["stage_3"]["rank_within_both_source_budgets"]
    return {"candidate_rule":"Within each method, compare its published 100% pooled checkpoint with bare unadapted Whisper on L2 development corpus WER using the common 424-token decode. Choose the unadapted model on a tie; retain the same choice on test.",
            "scope":"Sensitivity to allowing an unadapted candidate. Sequential stagewise optimizer resets, validation schedule, and order remain different.",
            "candidate_selected_by_method":choices,"rankings":ranked,"measurements":rows,
            "heldout_scores_for_dev_budget_winner":heldout}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry",type=Path,default=OUT/"evaluation_paths.json")
    ap.add_argument("--out",type=Path,default=OUT)
    args=ap.parse_args()
    registry = read(args.registry)
    if args.registry.resolve() != (OUT/"evaluation_paths.json").resolve() and args.out.resolve() == OUT.resolve():
        ap.error("Pass --out to a separate directory when evaluating a fixture registry")
    all_scores, all_groups, contrasts = [],[],[]
    all_ranks, evidence = {},{}
    for split in ("dev","test"):
        dirs=prediction_folders(registry, split)
        summaries={key:read(p/"summary.json") for key,p in dirs.items()}
        spec=[TARGETS[split],*SOURCES[split]]
        corpora=[load_corpus(split,v,dirs,summaries) for v in spec]
        scores, groups, ranks = score_trajectory(split,*corpora,accent_masks(corpora[0],split))
        all_scores.extend(scores)
        all_groups.extend(groups)
        all_ranks[split]=ranks
        evidence[split]={}
        for (ds,_,_),corpus in zip(spec,corpora):
            contrasts.extend(pair_results(corpus,split,ds))
            evidence[split][ds]={"manifest_sha256":corpus.manifest_sha256,
                "recording_id_sha256":hashlib.sha256("\n".join(corpus.ids).encode()).hexdigest(),
                "prediction_sha256":{"|".join(map(str,k)):d for k,d in corpus.prediction_sha256.items()}}
    comparison=rank_comparison(all_ranks,contrasts)
    sensitivity=pooled_base_option(all_scores,all_ranks)
    choices={}
    for label, ranking in all_ranks["dev"].items():
        method=ranking["best_eligible"]
        stage=0 if label=="pooled_100" else int(label[-1])
        regime="pooled" if not stage else "sequential"
        test=next((r for r in all_scores if (r["split"],r["regime"],r["stage"],r["method"])==("test",regime,stage,method)),None)
        choices[label]={"method_chosen_on_development":method,"heldout_scores_for_dev_choice":test}
    payload={"status":"complete","training_seed":18781,"stage_order":[list(g) for g in GROUPS],
        "rules":{"ranking":"Lower L2 corpus WER; tie by smaller worst source WER increase then method name. Eligible ranks filter on BOTH LibriSpeech changes <= +0.25 pp. Exact WER ties are identified in pairwise comparisons.",
                 "selection":"Development methods/checkpoints are chosen without held-out results; test rankings and eligibility are descriptive. The earlier checkpoint wins equal validation measurements.",
                 "pooled_reference":"Same four 100% pooled methods and three sequential condition groups; one seed/order and each method's specified optimization rule.",
                 "forgetting":"Current group WER minus its WER immediately after its own training stage, averaged equally over previously learned groups. Positive values indicate deterioration.",
                 "bootstrap":"5000 paired percentile draws with replacement, RNG seed 18781, identical clusters across both regimes and all methods in each split. L2 samples prompts conditional on the six observed speakers; LibriSpeech samples speakers. Intervals describe recording-cohort sampling conditional on selected fits.",
                 "contrasts":"For the six prespecified unordered method pairs, signs are method A minus B in percentage points, with negative favoring A. Interaction equals (A−B sequential final) minus (A−B pooled), using all four matched error vectors per draw. All 95% intervals are pointwise; no adjustment for multiple comparisons, parameter selection or seed/order variability."},
        "registry_sha256":sha(args.registry),"source_budget_pp":BUDGET,"bootstrap_seed":DRAW_SEED,"bootstrap_draws":DRAWS,
        "measurements":all_scores,"accent_group_measurements":all_groups,"rankings":all_ranks,"development_choices":choices,
        "pooled_vs_sequential_final":comparison,"pooled_unadapted_candidate_sensitivity":sensitivity,"paired_contrasts":contrasts,"evidence":evidence}
    args.out.mkdir(exist_ok=True,parents=True)
    save_csv(args.out/"sequential_method_scores.csv",all_scores)
    save_csv(args.out/"sequential_method_groups.csv",all_groups)
    save_csv(args.out/"sequential_method_paired.csv",contrasts)
    save_csv(args.out/"sequential_method_pooled_sensitivity.csv",sensitivity["measurements"])
    save_json(args.out/"sequential_method_ranking.json",payload)
    print(f"Verified {len(all_scores)} whole-split rows, {len(all_groups)} accent-group rows, {len(contrasts)} paired contrasts.",flush=True)


if __name__=="__main__":
    main()
