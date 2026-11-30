"""Append the verified four-method experiment to the previous evidence archive."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
PROJECT = HERE / "project"
REPO = HERE.parent / "whisper-l2arctic-peft"
ARCHIVE = HERE.parent / "Whisper_Proposal_Results/experiment-code-and-protocols.zip"
RUNS = PROJECT / "runs"
RANK = RUNS / "sequential-method-ranking-18781"
FULL = RUNS / "sequential_sft_prompt_18781"
ENCODER = RUNS / "sequential_encoder_adapter_18781"
ADDENDUM = "sequential_comparison"
METHODS = ("lora", "adapter", "sft", "prompt")
SPLITS = {
    "dev": {"l2_val_dual": 1007, "libri_dev_clean": 2703, "libri_dev_other": 2864},
    "test": {"l2_test_dual": 1011, "libri_test_clean": 2620, "libri_test_other": 2939},
}
SHARED_SCRIPTS = ("audit_sequential_predictions", "fit_sequential_sft_prompt", "freeze_sequential_sft_prompt_order",
                  "redecode_sequential_method_ranking", "report_sequential_method_ranking", "run_sequential_sft_prompt",
                  "score_sequential_method_ranking", "train_sequential_encoder_adapter",
                  "train_sequential_encoder_adapter_windows", "verify_sequential_sft_prompt")
PORTABLE_SCRIPTS = (*SHARED_SCRIPTS, "fit_frozen_sequential_stage", "prepare_sequential_ranking",
                    "sequential_deployments", "training_checkpoint", "verify_pooled_redecode",
                    "sequential_gradient_staging", "sequential_offloaded_adamw", "sequential_validation_offload",
                    "sequential_memory_placement", "verify_sequential_memory_placement","transfer_sequential_stage",
                    "bounded_sequential_reporting","relocated_sequential_reporting","seqbn_generation_cache","wider_standard_reporting")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    if isinstance(path, bytes):
        return hashlib.sha256(path).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def member(name):
    name = str(name)
    parsed = PurePosixPath(name)
    require(bool(name) and not parsed.is_absolute() and ".." not in parsed.parts and "\\" not in name
            and ":" not in name and parsed.as_posix() == name, f"Unsafe archive path {name!r}")
    return name


def project_path(name):
    return PROJECT / member(str(name).replace("\\", "/"))


def collect_relocated_qualification(put):
    """Verify sealed checks against canonical predictions, including original long singletons."""
    qual=HERE/"reporting_offload_qualification_v2"
    gate=HERE/"reporting_capacity/enable-qualified-cross-cache.json"
    sealed=read(gate)
    def native(path):
        put(path,f"{ADDENDUM}/as_run/windows/"+path.relative_to(HERE).as_posix())
    native(gate)
    fingerprints={"frozen_evaluator_sha256":PROJECT/"scripts/eval_whisper.py","transport_sha256":HERE/"seqbn_generation_cache.py",
                  "worker_sha256":HERE/"native_offloaded_reporting_probe.py","supervisor_sha256":HERE/"native_bounded_reporting.py"}
    for key,path in fingerprints.items():
        require(sha(path)==sealed[key],f"Scientific reporting source differs: {path}")
        if path.parent==HERE:native(path)
    for name in ("native_matched_source_parity.py","native_offload_source_parity.py",
                 "native_seqbn_headroom_controller.py","native_seqbn_headroom_retry.py"):
        native(HERE/name)
    names=["verified-"+m+".json" for m in ("base","lora","adapter","prompt","sft")]
    names += ["verified-source-long-"+m+".json" for m in ("base","prompt","sft")]
    require(set(sealed["receipts"])==set(names),"Incomplete FP16 cache relocation qualifications")
    fields=("id","reference","hypothesis","reference_normalized","hypothesis_normalized","generation_limit_reached",
            "hits","substitutions","deletions","insertions")
    total=0
    max_peak=0
    for name in names:
        receipt=qual/name
        require(sha(receipt)==sealed["receipts"][name],f"Changed capacity qualification at {name}")
        native(receipt)
        evidence=read(receipt)
        verify_dir=Path(evidence["output"]).resolve()
        require(verify_dir.is_relative_to(qual) and evidence["returncode"]==0 and read(verify_dir/"summary.json")["status"]=="complete",
                "Unsuccessful cache relocation qualification")
        for file in verify_dir.iterdir():
            if file.name in ("RESULTS.md","run_config.json","summary.json","offload_traffic.json","qualification_manifests.json") or file.name.endswith((".metrics.json",".predictions.jsonl",".qualification-manifest.jsonl")):
                native(file)
        long="qualified_source_subsets" in evidence
        data=evidence["qualified_source_subsets" if long else "cohorts"]
        local_count=0
        for ds,details in data.items():
            reference=Path(evidence.get("reference") or details["native_or_archived_match_reference"]).resolve()
            require(reference.is_relative_to(qual) or reference.is_relative_to(RANK), "Reference is outside the common runtime")
            gold_path=reference/(ds+".predictions.jsonl")
            gold_hash=next(details[key] for key in ("source_ref_sha256","full_reference_predictions_sha256","reference_predictions_sha256") if key in details)
            require(sha(gold_path)==gold_hash,f"Qualification reference changed at {gold_path}")
            gold=[json.loads(line) for line in gold_path.read_bytes().splitlines()]
            actual=[json.loads(line) for line in (verify_dir/(ds+".predictions.jsonl")).read_bytes().splitlines()]
            ids=[r["id"] for r in actual]
            if long:
                extra=details.get("long_ids",details.get("source_prefix_and_long_ids",[])[-2:])
                require(ids==[r["id"] for r in gold[:32]]+extra and len(ids)==34 and all(r["duration_seconds"]>30 for r in actual[-2:]),
                        "Cache check did not preserve the original full batch and long singletons")
            else:
                require(ids==[r["id"] for r in gold[:32]],"Cache check did not use the original physical batch")
            baseline={r["id"]:r for r in gold}
            for row in actual:
                require(all(row[k]==baseline[row["id"]][k] for k in fields),f"Relocated decode differs in {name}/{ds}/{row['id']}")
            max_peak=max(max_peak,details["peak_allocated_mib"])
            local_count+=len(actual)
            if reference.is_relative_to(qual):
                for file in reference.iterdir():
                    if file.name in ("RESULTS.md","run_config.json","summary.json","qualification_manifests.json","ordinary-reference-only") or file.name.endswith((".metrics.json",".predictions.jsonl",".qualification-manifest.jsonl")):
                        native(file)
        require(local_count==evidence.get("rows",evidence.get("recordings")),"Qualified recording count differs")
        total+=local_count
    require(total==556==sealed["records_checked_with_overlapping_cohorts"] and max_peak==sealed["maximum_observed_peak_mib"],
            "Cache qualification count or peak differs")
    return sealed


def collect_wider_qualification(put):
    qualified=[]
    files={"evaluator":PROJECT/"scripts/eval_whisper.py","standard_worker":HERE/"native_bounded_reporting.py",
           "qualification_manifest_worker":HERE/"native_offloaded_reporting_probe.py",
           "one_batch_manifest_builder":HERE/"native_seqbn_headroom_retry.py","wider_supervisor":HERE/"native_wider_reporting_controller.py"}
    def add(path):
        put(path,f"{ADDENDUM}/as_run/windows/"+path.relative_to(HERE).as_posix())
    add(files["wider_supervisor"])
    full=RANK/"common_pooled_adapter_test/libri_test_clean.predictions.jsonl"
    group=[json.loads(line) for line in full.read_bytes().splitlines()[511:543]]
    for receipt in (HERE/"reporting_wide_standard").glob("qualified-*.json"):
        proof=read(receipt)
        require(proof["fingerprints"]=={k:sha(v) for k,v in files.items()} and proof["returncode"]==0
                and proof["frozen_pooled_seqbn_reference_sha256"]==sha(full) and proof["original_one_based_rows"]==[512,543]
                and proof["minimum_sampled_driver_free_mib"]>=900 and proof["physical_margin_at_admission_mib"]>=900,
                "Wider standard-cache qualification changed")
        folder=Path(proof["output"]).resolve()
        require(folder.parent==HERE/"reporting_offload_qualification_v2/single-hard-batch-controls","Unexpected stress-control folder")
        result=folder/"libri_test_clean.predictions.jsonl"
        rows=[json.loads(line) for line in result.read_bytes().splitlines()]
        fields=("id","reference","hypothesis","reference_normalized","hypothesis_normalized","generation_limit_reached",
                "hits","substitutions","deletions","insertions")
        require(len(rows)==len(group)==proof["exact_recording_count"]==32 and tuple(proof["matched_fields"])==fields
                and all(a[k]==b[k] for a,b in zip(rows,group) for k in fields)
                and [r["id"] for r in rows if r["generation_limit_reached"]]==proof["exact_generation_limit_ids"]==["libri_2961-961-0022"],
                "Wider standard-cache stress control disagrees")
        add(receipt)
        attempt=Path(proof["log"]).parent/"attempt.json"
        require(attempt.parent.parent==HERE/"reporting_capacity/attempts" and read(attempt)["returncode"]==0,
                "Unknown stress-run provenance")
        add(attempt)
        for item in folder.iterdir():
            if item.name in ("summary.json","run_config.json","RESULTS.md","qualification_manifests.json","ordinary-reference-only") or item.name.endswith((".metrics.json",".predictions.jsonl",".qualification-manifest.jsonl")):
                add(item)
        manifests=read(folder/"qualification_manifests.json")
        for filename in manifests.values():
            path=Path(filename).resolve()
            require(path.is_relative_to(folder) and path.suffix==".jsonl","Unexpected stress manifest")
            add(path)
        qualified.append(proof["cap_mib"])
    return qualified


def collect():
    files = {}
    def put(path, dest=None):
        require(path.is_file(), f"Missing required evidence: {path}")
        name = member(dest or path.relative_to(PROJECT).as_posix())
        require(name not in files or sha(files[name]) == sha(path), f"Conflicting evidence: {name}")
        files[name] = path
    def index(folder, names):
        for name in names:
            put(folder / name)
    def metadata(folder):
        if folder.is_dir():
            for path in folder.glob("*.json"):
                put(path)

    # A completion flag alone cannot establish the exact cohort or training selection.
    score = read(RANK / "sequential_method_ranking.json")
    audit = read(RANK / "independent_prediction_audit.json")
    archive_compare = read(RANK / "archived_pooled_redecode_audit.json")
    require(score["status"] == audit["status"] == "complete" and audit["logical_method_stage_split_entries"] == 34,
            "Incomplete independent audit or ranking")
    require(len(score["measurements"]) == 34 and len(score["accent_group_measurements"]) == 102
            and len(score["paired_contrasts"]) == 132, "Incomplete ranking tables")
    require(score["registry_sha256"] == sha(RANK / "evaluation_paths.json"), "Scoring registry changed")
    checked = audit["all_distinct_evaluations"]
    require(not checked["mismatch_counts"] and checked["recording_rows_with_mismatch"] == 0, "Independent audit mismatches")
    require(archive_compare["complete"] and archive_compare["dataset_decodes"] == 30
            and archive_compare["paired_predictions"] == 65720, "Incomplete archived/common pooled comparisons")
    fit = read(FULL / "fit_verification.json")
    require(fit["status"] == "verified" and fit["stage_fits"] == 6 and fit["candidate_validations"] == 24,
            "The six full/prompt selections are unverified")
    modes=read(FULL/"fit_execution_modes.json")
    require(modes["protocol_sha256"] == sha(FULL/"protocol.json") and len(modes["stage_fits"]) == 6
            and modes["receipt_verification_sha256"] == sha(FULL/"fit_verification.json"), "Incomplete execution-mode evidence")
    source = read(HERE / "libri_staging_verification.json")
    require(source["globally_distinct_manifest_ids"] == 11126 and len(source["splits"]) == 4, "Incomplete source evidence")
    require(all(s["verified_embedded_pcm_md5"] == s["same_source_flac_bytes"] == s["recordings"] for s in source["splits"].values()),
            "Source verification did not cover all corpus bytes and decoded PCM")
    registry, deployments = read(RANK / "evaluation_paths.json"), read(RANK / "deployments.json")
    require(set(registry["pooled"]) == set(METHODS) == set(registry["sequential"]) == set(deployments),
            "The four methods are not represented in the registry")
    trails = [registry["base"], *registry["pooled"].values()]
    for method in METHODS:
        require(set(registry["sequential"][method]) == {"1","2","3"} == set(deployments[method]), f"Missing stages: {method}")
        trails.extend(registry["sequential"][method].values())
    folders = {}
    for trail in trails:
        require(set(trail) == set(SPLITS), "Incomplete dev/test pair")
        for part, relative in trail.items():
            path = project_path(relative)
            require(path.parent == RANK and path.name.startswith("common_"), f"Expected a common-runtime decode at {path}")
            require(folders.setdefault(path, part) == part, "A decode directory maps to different splits")
    evidence = {project_path(name): val for name, val in audit["evaluations"].items()}
    require(set(folders) == set(evidence) and len(folders) == checked["distinct_evaluation_folders"], "Independent folder coverage differs")
    for path, part in folders.items():
        summary = read(path / "summary.json")
        require(summary["status"] == "complete" and set(summary["datasets"]) == set(SPLITS[part]), f"Partial decode at {path}")
        require(sha(path / "summary.json") == evidence[path]["summary_sha256"], f"Changed summary at {path}")
        index(path, ["summary.json", "run_config.json", "RESULTS.md"])
        for ds, count in SPLITS[part].items():
            checked_ds = evidence[path]["datasets"][ds]
            expected = path / (ds + ".predictions.jsonl")
            require(summary["datasets"][ds]["utterances"] == count == checked_ds["recording_rows"]
                    and sha(expected) == checked_ds["prediction_sha256"], f"Changed audited predictions at {expected}")
            put(expected)
            put(path / (ds + ".metrics.json"))
    capacity=HERE/"reporting_capacity"
    bounded={}
    primary_root=RANK/"primary_target_readout"
    paired_early=read(RANK/"primary_vs_common_target_audit.json")
    require(paired_early["status"]=="complete" and paired_early["paired_recordings"]==8088 and len(paired_early["comparisons"])==8,
            "The eight early/registered endpoint comparisons are incomplete")
    put(RANK/"primary_vs_common_target_audit.json")
    put(primary_root/"primary_target_readout.json")
    audits=HERE/"standalone_heldout_audits"
    provenance=read(audits/"receipt.json")
    require(provenance["base_and_eight_heldout_source_prediction_rows"]==50031 and provenance["paired_early_and_formal_target_rows"]==8088,
            "Incomplete independent endpoint proof")
    standalone=f"{ADDENDUM}/standalone_heldout_audits"
    put(audits/"receipt.json",standalone+"/receipt.json")
    put(HERE/"capture_heldout_audit_proofs.py",standalone+"/capture_heldout_audit_proofs.py")
    observed=provenance["original_and_portable"]
    require(set(observed)=={"whisper18781-independent-source-formal.json","whisper18781-independent-target-formal.json",
                            "whisper18781-independent-target-primary.json","whisper18781_independent_primary.py","whisper18781_independent_source.py",
                            "whisper18781_official_score_crosscheck.py"},
            "Incomplete independent endpoint programs or outputs")
    for name,digests in observed.items():
        require(sha(audits/name)==digests["portable_sha256"],"Portable endpoint proof differs")
        original=audits/"originals"/name if name.endswith(".json") else audits/name
        require(sha(original)==digests["original_sha256"],"Original independent endpoint proof differs")
        put(audits/name,standalone+"/"+name)
    for rows in paired_early["comparisons"]:
        early,formal=project_path(rows["early"]),project_path(rows["formal"])
        require(early.parent==primary_root and formal in folders and folders[formal]=="test"
                and sha(early/"l2_test_dual.predictions.jsonl")==rows["early_predictions_sha256"]
                and sha(formal/"l2_test_dual.predictions.jsonl")==rows["formal_predictions_sha256"],
                "Priority or registered target evidence changed")
        index(early,["summary.json","run_config.json","RESULTS.md","l2_test_dual.metrics.json","l2_test_dual.predictions.jsonl"])
    relocated,wider={},{}
    for path in (capacity/"attempts").glob("*/attempt.json"):
        job=read(path)
        target=Path(job["output"]).resolve()
        priority=target.is_relative_to(RANK/"primary_target_readout") and (target/"summary.json").is_file()
        if not (target in folders or priority):
            continue
        require(job["mode"] in ("ordinary","bounded","cross-kv-offload","larger-standard-cap"),"Unexpected scientific reporting mode")
        put(path,f"{ADDENDUM}/as_run/windows/"+path.relative_to(HERE).as_posix())
        if job["mode"]=="bounded":
            bounded[path]=job
        if job["mode"]=="larger-standard-cap":
            wider[path]=job
        if job["mode"]=="cross-kv-offload":
            relocated[path]=job
            traffic=path.parent/"cache-activity.json"
            if traffic.exists():
                require(read(traffic)==job["cache_activity"],"Cache traffic differs from attempt receipt")
                put(traffic,f"{ADDENDUM}/as_run/windows/"+traffic.relative_to(HERE).as_posix())
    if relocated:
        gate=collect_relocated_qualification(put)
        for path,job in relocated.items():
            require(job["cap_mib"]>=gate["maximum_observed_peak_mib"]+96
                    and "initial_completed_rows" in job and "final_completed_rows" in job, "Unqualified cache relocation")
    if wider:
        qualified=collect_wider_qualification(put)
        for path,job in wider.items():
            require(any(cap<=job["cap_mib"] for cap in qualified) and job["free_start_mib"]>=job["cap_mib"]+900,
                    "Unqualified wider standard-cache scientific decode")
    if bounded:
        proven=[]
        for path in (capacity/"qualification").glob("verified-*.json"):
            proof=read(path)
            signature=proof["signature"]
            if (proof["returncode"] != 0 or signature["evaluator_sha256"] != sha(PROJECT/"scripts/eval_whisper.py")
                    or signature["base_protocol_sha256"] != sha(RANK/"common_base_dev/run_config.json")):
                continue
            matched=proof["prefix_results"]
            if set(matched)!=set(SPLITS["dev"]) or any(rec["recordings"]!=96 or rec["exact_transcript_flag_count_matches"]!=96 for rec in matched.values()):
                continue
            require(all(sha(RANK/"common_base_dev"/(n+".predictions.jsonl"))==h
                        for n,h in signature["reference_prediction_sha256"].items()),"Bounded qualification reference changed")
            proven.append(proof["cap_mib"])
            put(path,f"{ADDENDUM}/as_run/windows/"+path.relative_to(HERE).as_posix())
        for path,job in bounded.items():
            require(any(cap<=job["cap_mib"] for cap in proven), f"Unqualified formal decode: {job['output']}")
            put(path,f"{ADDENDUM}/as_run/windows/"+path.relative_to(HERE).as_posix())
    index(RANK, ["evaluation_paths.json", "deployments.json", "frozen_protocol.json", "sequential_method_ranking.json",
                 "independent_prediction_audit.json", "archived_pooled_redecode_audit.json"])
    for name, count in (("scores",34),("groups",102),("paired",132),("pooled_sensitivity",8)):
        path=RANK/f"sequential_method_{name}.csv"
        with path.open(encoding="utf-8",newline="") as stream:
            require(sum(1 for _ in csv.DictReader(stream)) == count, f"Incomplete CSV {path}")
        put(path)

    index(FULL, ["protocol.json","stage0.json","expected_order_sha256.json","fit_verification.json","fit_execution_modes.json",
                 *(f"stage{i}_order_indices.json" for i in range(1,4))])
    index(ENCODER, ["frozen_protocol.json","windows_continuation_protocol.json","expected_lora_order_sha256.json"])
    require(sha(PROJECT/"scripts/eval_whisper.py") == read(RANK/"frozen_protocol.json")["evaluator_sha256"], "As-run evaluator differs")
    require(sha(PROJECT/"scripts/train_sequential_encoder_adapter_windows.py") == read(ENCODER/"windows_continuation_protocol.json")["worker_sha256"],
            "As-run Windows encoder trainer differs")
    for method in ("sft","prompt"):
        for stage in (1,2,3):
            folder = FULL/method/f"stage{stage}"
            receipt = read(folder/"deployment.json")
            require(receipt == deployments[method][str(stage)], f"Deployment registry disagrees: {folder}")
            put(folder/"deployment.json")
            attempt = project_path(receipt["attempt"])
            require(attempt.parent == folder / "attempts" and read(attempt/"fit_summary.json") == receipt, f"Misidentified selected attempt at {attempt}")
            if method=="sft" and stage==3:
                retired=folder/"attempts/001"
                plan=read(retired/"throughput_timing_plan.json")
                decision=read(retired/"non_deployed_attempt.json")
                require(retired != attempt and decision["status"] == "non_deployed_throughput_attempt"
                        and decision["decision"] == "switch_to_verified_offload" and decision["before_first_epoch_evaluation"]
                        and decision["declared_utc"] == plan["declared_utc"]
                        and decision["elapsed_seconds"] >= plan["window_seconds"]
                        and decision["observed_seconds_per_update"] >= plan["switch_if_mean_seconds_per_completed_update_at_least"],
                        "Non-deployed throughput attempt lacks its prior rule or decision")
                index(retired, ["throughput_timing_plan.json","throughput_decision.json","non_deployed_attempt.json"])
                second=folder/"attempts/002"
                retired_second=read(second/"non_deployed_attempt.json")
                gate=read(HERE/"authorize_stage3_wsl_handoff.json")
                require(second != attempt and retired_second["status"]=="non_deployed_throughput_attempt"
                        and retired_second["authorization"]==gate and gate["authorized"] and not gate["first_epoch_validation_started"]
                        and gate["seconds_per_update"]>=gate["threshold_seconds_per_update"]
                        and retired_second["incoming_sha256"]==receipt["incoming_weights_sha256"],
                        "The second retirement and its cross-host handoff do not match")
                index(second,["non_deployed_attempt.json","execution_protocol.json","low_memory_protocol.json"])
                put(HERE/"authorize_stage3_wsl_handoff.json",f"{ADDENDUM}/as_run/windows/authorize_stage3_wsl_handoff.json")
            index(attempt, ["fit_summary.json","execution_protocol.json","config.json","training_log.jsonl"])
            execution = read(attempt/"execution_protocol.json")
            code=[(PROJECT/"scripts/fit_sequential_sft_prompt.py","native_trainer_sha256")]
            if receipt.get("execution_platform","").startswith("WSL"):
                code.append((PROJECT/"scripts/fit_stage3_wsl_qualified.py","entrypoint_sha256"))
                control=FULL/"wsl_stage3_exclusive"
                index(control,["started.json","qualification.json","continue.json","windows_publication.json",
                               "rate_samples.jsonl","rate_summary.json"])
                index(FULL/"execution_checks",["native_lowmem_sft_verified.json","native_checkpoint_flush_verification.json",
                                               "sft_stage3_execution_route.json","authorize_stage3_wsl_handoff.json"])
                put(attempt/"first_three_updates.json")
                qualification,verdict=read(control/"qualification.json"),read(control/"continue.json")
                incoming=qualification["incoming_validation"]
                require(qualification["all_three_pass"] and len(qualification["updates"])==3
                        and incoming["recordings"]==336 and not incoming["raw_hypothesis_or_limit_differences"]
                        and qualification["incoming_sha256"]==receipt["incoming_weights_sha256"]
                        and verdict["continue"] and verdict["attempt"]==receipt["attempt"]
                        and verdict["timing_target_passed"] == (verdict["mean_seconds_per_update"] <= verdict["timing_target_seconds_per_update"]),
                        "WSL compatibility qualification or timing decision differs")
                require(read(REPO/"protocols/sequential_18781/sft_stage3_wsl_qualification.json")==qualification
                        and read(REPO/"protocols/sequential_18781/sft_stage3_wsl_continuation.json")==verdict,
                        "Publication receipts differ from the authoritative WSL qualification")
                mirror=read(control/"windows_publication.json")
                weight=project_path(receipt["checkpoint"])/"model.safetensors"
                proof=mirror["file_sha256"]
                require(proof[weight.relative_to(PROJECT).as_posix()]==receipt["deployed_weights_sha256"]==mirror["published_selected_sha256"],
                        "Cross-platform selected-weight receipt differs")
                for relative,expected_hash in proof.items():
                    copied=project_path(relative)
                    if copied.suffix in (".json",".jsonl") or (copied==weight and copied.is_file()):
                        require(sha(copied)==expected_hash, f"WSL-to-Windows evidence fingerprint differs: {relative}")
                for script in ("fit_stage3_wsl_qualified","publish_wsl_sequential_sft3","diagnose_final_stage_wsl","record_wsl_stage3_rates"):
                    put(PROJECT/"scripts"/(script+".py"))
                put(HERE/"cutover_stage3_to_wsl.py",f"{ADDENDUM}/as_run/windows/cutover_stage3_to_wsl.py")
            else:
                code.extend([(HERE/"fit_native_frozen_stage.py","entrypoint_sha256"),
                             (HERE/"native_checkpoint_windows.py","windows_file_sync_sha256")])
            for path,field in code:
                require(sha(path) == execution[field], f"As-run source does not match selected attempt: {path}")
            low_memory = attempt / "low_memory_protocol.json"
            if low_memory.exists():
                spec = read(low_memory)
                require((spec["effective_batch"],spec["native_microbatch"],spec["validation_dtype"],spec["validation_batch"],spec["max_new_tokens"])
                        == (16, 4 if method=="prompt" else 1, "float32", 16, 424), "Changed low-memory training or validation protocol")
                proof=HERE/f"native_lowmem_{method}_verified.json"
                require(read(proof)["status"]=="pass" and sha(proof)==spec["verification_sha256"], "Low-memory proof mismatch")
                put(proof,f"{ADDENDUM}/as_run/windows/{proof.name}")
                put(HERE/"probe_native_memory_preserving.py",f"{ADDENDUM}/as_run/windows/probe_native_memory_preserving.py")
                put(low_memory)
                put(attempt/"low_memory_execution.json")
                for filename,expected_hash in spec["code_sha256"].items():
                    require(member(filename)==Path(filename).name, "Unexpected low-memory module path")
                    local=HERE/filename
                    if local.is_file():
                        dest=f"{ADDENDUM}/as_run/windows/{filename}"
                    else:
                        local=PROJECT/"scripts"/filename
                        dest="scripts/"+filename
                    require(sha(local)==expected_hash, f"Low-memory trainer differs: {filename}")
                    put(local,dest)
            validation = receipt["validation"]
            require([v["epoch"] for v in validation] == [0,1,2,3], f"Incomplete candidates: {attempt}")
            for val in validation:
                predictions = project_path(val["predictions"])
                require(predictions.parent == attempt/f"validation_epoch_{val['epoch']}", "Unexpected candidate evidence path")
                put(predictions)
                put(predictions.parent / "l2_val_dual.metrics.json")
            if receipt["checkpoint"]:
                metadata(project_path(receipt["checkpoint"]))
            if (attempt/"best/current.json").exists():
                put(attempt/"best/current.json")
    for stage in (1,2,3):
        folder = ENCODER/f"stage{stage}"
        receipt = read(folder/"deployment.json")
        require(receipt == deployments["adapter"][str(stage)] and len(receipt["validation"]) == 4,
                f"Incomplete encoder selection for stage {stage}")
        put(folder/"deployment.json")
        metadata(project_path(receipt["checkpoint"]))
        if (folder/"windows_progress.json").is_file():
            put(folder/"windows_progress.json")
        put(RUNS/"proposal-sequence-18781"/"lora"/f"stage{stage}"/"train_summary.json")
    put(PROJECT/"models/whisper-small/normalizer.json")
    for name in (*SHARED_SCRIPTS, "run_sequential_method_ranking"):
        put(PROJECT/"scripts"/(name+".py"))
    for name in ("fit_native_frozen_stage.py","native_checkpoint_windows.py","supervise_native_prompt_sft.py","native_bounded_reporting.py","priority_target_ranking.py","crosscheck_primary_readout.py",
                 "verify_native_checkpoint_flush.py","stage_verified_librispeech.py","fetch_libri_pinned.py",
                 "verify_archived_pooled_redecode.py","summarize_native_stage_execution.py","watch_full_stage3_throughput.py"):
        put(HERE/name, f"{ADDENDUM}/as_run/windows/{name}")
    for name in ("frozen-sequential-inputs-verification.json","libri_staging_verification.json","native_checkpoint_flush_verification.json"):
        put(HERE/name, f"{ADDENDUM}/as_run/windows/{name}")
    put(HERE/"netcache/official-openslr-12/pinned-parquet-metadata.json",f"{ADDENDUM}/as_run/windows/netcache/official-openslr-12/pinned-parquet-metadata.json")
    for name in PORTABLE_SCRIPTS:
        put(REPO/"scripts"/(name+".py"), f"{ADDENDUM}/portable/scripts/{name}.py")
    for name in ("comparison","encoder_adapter","encoder_adapter_continuation","full_and_prompt","unadapted","librispeech",
                 "native_lowmem_sft_verified","native_lowmem_prompt_verified","sft_stage3_wsl_qualification","sft_stage3_wsl_continuation",
                 "bounded_reporting_qualification","relocated_reporting_qualification","wider_standard_reporting_qualification"):
        put(REPO/f"protocols/sequential_18781/{name}.json", f"{ADDENDUM}/portable/protocols/sequential_18781/{name}.json")
    for name in (".gitattributes", "SEQUENTIAL_RANKING.md"):
        put(REPO/name,f"{ADDENDUM}/portable/{name}")
    for filename in ("sequential-method-ranking.html","sequential-method-ranking-zh.html"):
        report=ARCHIVE.parent/filename
        put(report,f"{ADDENDUM}/reports/{filename}")
        put(RANK/"deployments.json",f"{ADDENDUM}/reports/data/sequential_method_deployments.json")
        for table in ("scores","groups","paired","pooled_sensitivity"):
            csv_name=f"sequential_method_{table}.csv"
            put(RANK/csv_name,f"{ADDENDUM}/reports/data/{csv_name}")
    put(Path(__file__),f"{ADDENDUM}/extend_sequential_evidence.py")
    return files


def inventory(archive):
    with ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate ZIP path")
        sums = {}
        checksum_file = z.read("SHA256SUMS")
        for line in checksum_file.decode("utf-8").splitlines():
            digest,name=line.split("  ",1)
            require(member(name) not in sums, f"Duplicate inventory entry {name}")
            sums[name]=digest
        require(set(sums) == set(names)-{"SHA256SUMS"}, "ZIP inventory does not cover all members")
        for name, expected in sums.items():
            with z.open(name) as stream:
                require(hashlib.file_digest(stream,"sha256").hexdigest() == expected, f"Corrupt ZIP member {name}")
        return sums, checksum_file


def extend(archive, files, semantic_audit=None):
    original_sha = sha(archive)
    previous, old_inventory = inventory(archive)
    marker = f"{ADDENDUM}/predecessor.json"
    hashes = {name:sha(value) for name,value in files.items()}
    if marker in previous:
        require(all(previous.get(k)==v for k,v in hashes.items()), "Existing extension differs from current evidence")
        if semantic_audit:
            semantic_audit(archive)
        print("Verified previously extended archive", archive)
        return
    files = dict(files)
    files[marker] = (json.dumps({"archive_sha256": original_sha, "prior_members":len(previous)+1,
                                "original_sha256sums_sha256":sha(old_inventory)},indent=2)+"\n").encode()
    files[f"{ADDENDUM}/prior_SHA256SUMS"] = old_inventory
    files[f"{ADDENDUM}/README.md"] = (
        "# Four-method sequential comparison\n\n"
        "The registered common-runtime outputs, all completed stage selections, per-utterance predictions, "
        "word-error audits and scoring tables are under runs/. Training scores and candidate predictions come only "
        "from each deployed full/prompt attempt. Timing and withdrawal records identify both Windows Full FT "
        "stage-3 attempts stopped before the first epoch-end evaluation. The successful cross-host fit includes "
        "its qualification and SHA-256 publication receipts. "
        "The encoder stage receipts record each candidate validation WER. "
        "The secondary CPU auditors and their path-portable held-out results are in standalone_heldout_audits/. "
        "The held-out SeqBn headroom controller delegated its difficult test-clean batch to ordinary evaluation. "
        "Its dynamic raised-cap worker was not used on that endpoint. "
        "The original project scripts remain at scripts/. Native Windows wrapper sources and source verification "
        "are under as_run/windows/. For these wrappers project/ refers to the extracted experimental root. "
        "For a new run, overlay portable/ on a fresh project checkout and follow its SEQUENTIAL_RANKING.md. "
        "The original package inventory is preserved as prior_SHA256SUMS. The root SHA256SUMS covers the union.\n"
    ).encode()
    expected=dict(previous)
    for name,value in files.items():
        member(name)
        require(name!="SHA256SUMS", "The checksum inventory is generated")
        digest=sha(value)
        require(name not in expected or expected[name]==digest, f"Prior member would change: {name}")
        expected[name]=digest
    fd,tempname=tempfile.mkstemp(prefix=archive.name+".",suffix=".tmp",dir=archive.parent)
    os.close(fd)
    temp=Path(tempname)
    try:
        with ZipFile(archive) as src, ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=5) as out:
            out.comment=src.comment
            for info in src.infolist():
                if info.filename != "SHA256SUMS":
                    with src.open(info) as old,out.open(info,"w") as new:
                        shutil.copyfileobj(old,new)
            for name,value in sorted(files.items()):
                if name not in previous:
                    if isinstance(value,bytes):
                        out.writestr(name,value)
                    else:
                        out.write(value,name)
            out.writestr("SHA256SUMS","".join(f"{digest}  {name}\n" for name,digest in sorted(expected.items())))
        new_inventory,_=inventory(temp)
        require(new_inventory==expected, "Built ZIP differs from expected union")
        if semantic_audit:
            semantic_audit(temp)
        require(sha(archive)==original_sha, "Original archive was modified concurrently")
        with temp.open("r+b") as handle:
            os.fsync(handle.fileno())
        temp.replace(archive)
        print(f"Verified {len(previous)+1} prior members and {len(expected)-len(previous)} additions: {archive}")
    finally:
        temp.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=ARCHIVE)
    args=parser.parse_args()
    # The extension always requires complete audited live outputs before opening the previous archive.
    assets=collect()
    location=PROJECT/"scripts/package_proposal.py"
    spec=importlib.util.spec_from_file_location("proposal_archive_audit",location)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    extend(args.archive.resolve(),assets,module.audit)
