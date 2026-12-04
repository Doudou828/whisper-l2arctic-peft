"""Build the shareable report after all proposal experiment branches have completed."""
from datetime import datetime, timezone
import csv
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from package_proposal import build_archive

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"runs"
DEST=Path(os.environ.get("WHISPER_REPORT_DIR","/mnt/c/Users/Dongfeng Li/Documents/ChatGPT/18781/Whisper_Proposal_Results"))
CONFIRM=RUN/"joint-confirmation-18781-18783"
REPLAY=RUN/"paired_adapter_18781"
AMOUNT=RUN/"data_efficiency_18781"
SEQ=RUN/"proposal-sequence-18781"
PILOT=RUN/"joint-pilot-18781-clean-other"
T=["l2_test_dual","libri_test_clean","libri_test_other"]
D=["l2_val_dual","libri_dev_clean","libri_dev_other"]
METHODS=["lora","sft","bottleneck","prompt"]
STAGES=["lora","fta","cssvd","replay"]
NAMES={"lora":"LoRA","sft":"Full fine-tuning","bottleneck":"Encoder adapter","prompt":"Soft prompt",
       "fta":"Weight averaging","cssvd":"Continual SSVD","replay":"Replay"}
COLORS=["#1c6686","#ad5534","#267454","#795895"]
LABELS=["L2-ARCTIC","LibriSpeech clean","LibriSpeech other"]


def read(p):
    return json.loads(p.read_text())


def copy(p,destination=None):
    dst=DEST/"data"/(destination or p.name)
    dst.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(p,dst)
    return dst


def tab(head,rows):
    esc=lambda x:html.escape(str(x))
    return '<div class="table"><table><thead><tr>'+''.join('<th>'+esc(h)+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>'


def f(x):
    return "—" if x is None else f"{x:.3f}"


def delta(x):
    return f"{x:+.3f}"


def interval(c):
    return f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def link(file,text):
    return '<a href="'+html.escape(file,quote=True)+'">'+html.escape(text)+'</a>'


def figures(confirmation,amount,seq):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#253947","xtick.color":"#253947","ytick.color":"#253947",
                         "font.family":"DejaVu Sans","savefig.facecolor":"white","figure.facecolor":"white"})
    fig,axs=plt.subplots(1,3,figsize=(12.2,3.8),layout="constrained")
    for k,(ax,ds) in enumerate(zip(axs,T)):
        for j,method in enumerate(METHODS):
            rows=sorted((r for r in amount["measurements"] if r["method"]==method),key=lambda r:r["fraction_percent"])
            x=[r["fraction_percent"] for r in rows]; y=[r["test"]["delta_pp"][ds] for r in rows]
            ax.plot(range(3),y,"o-",color=COLORS[j],label=NAMES[method],lw=2)
        ax.axhline(0,color="#71818a",lw=.8)
        if k:ax.axhline(.25,color="#667580",ls="--",lw=1,label="Retention limit")
        ax.set_xticks(range(3),["10%","30%","100%"]);ax.set_title(LABELS[k])
        ax.set_xlabel("Target data used");ax.grid(axis="y",alpha=.18)
        if k==0:ax.set_ylabel("Test WER change from base (pp)")
    handles,labels=axs[-1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=5,frameon=False)
    fig.savefig(DEST/"data-amount.png",dpi=175);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12.2,3.9),layout="constrained")
    for gi,ax in enumerate(axs,1):
        for j,m in enumerate(STAGES):
            rows=sorted((r for r in seq["rows"] if r["split"]=="test" and r["method"]==m),key=lambda r:r["stage"])
            ax.plot(range(4),[r[f"group{gi}_wer"] for r in rows],"o-",color=COLORS[j],label=NAMES[m],lw=2)
        ax.axvline(gi,color="#71818a",ls=":",lw=1)
        ax.set_title(" + ".join(seq["accent_groups"][gi-1]));ax.set_xlabel("Completed training stage")
        ax.set_xticks([0,1,2,3]);ax.grid(axis="y",alpha=.18)
        if gi==1:ax.set_ylabel("Held-out WER (%)")
    fig.legend(*axs[-1].get_legend_handles_labels(),loc="outside lower center",ncols=4,frameon=False)
    fig.savefig(DEST/"accent-retention.png",dpi=175);plt.close(fig)


def main():
    conf=read(CONFIRM/"confirmation_results.json")
    replay=read(REPLAY/"paired_results.json")
    amount=read(AMOUNT/"data_efficiency_results.json")
    seq=read(SEQ/"sequential_results.json")
    controls_file=next(RUN.rglob("encoder_controls_results.json"))
    assert conf["status"]==amount["status"]==seq["status"]=="complete"
    assert len(conf["splits"]["test"])==3 and len(amount["measurements"])==12
    assert len(seq["rows"])==32 and len(seq["training"])==13 and set(replay["wer"])==set(D+T)
    DEST.mkdir(exist_ok=True,parents=True)
    figures(conf,amount,seq)
    for p in [CONFIRM/"confirmation_results.json",CONFIRM/"confirmation_scores.csv",REPLAY/"paired_results.json",
              REPLAY/"paired_report.md",AMOUNT/"data_efficiency_results.json", AMOUNT/"data_efficiency.csv", AMOUNT/"data_efficiency_report.md",
              AMOUNT/"data_efficiency.png", AMOUNT/"generation_cap_diagnostic.json", AMOUNT/"verification.json",
              AMOUNT/"data_amount_interaction_dev.json", AMOUNT/"data_amount_interaction_test.json", SEQ/"sequential_results.json",
              SEQ/"sequential_wer.csv",controls_file,PILOT/"pilot_report.html",PILOT/"pilot_results.json",PILOT/"paired_development_comparison.json"]:
        copy(p)
    enc_csv=list(controls_file.parent.glob("*control*.csv"))
    for p in enc_csv:copy(p)
    for p,s in [(CONFIRM/"frozen_protocol.json","confirmatory"),(REPLAY/"protocol.json","adapter-replay"),
                (controls_file.parent/"frozen_protocol.json","encoder-controls"),(AMOUNT/"frozen_protocol.json","data-amount"),(SEQ/"frozen_protocol.json","sequential"),
                (ROOT/"data/followup_18781/protocol.json","data-manifests"),(ROOT/".pilot-cache/l2-v5/source.json","corpus-source")]:
        copy(p,"protocol-"+s+".json")
    ranking_path = RUN/"sequential-method-ranking-18781/sequential_method_ranking.json"
    ranking = read(ranking_path) if ranking_path.exists() else None
    if ranking is not None:
        subprocess.run([sys.executable, str(ROOT/"scripts/report_sequential_method_ranking.py"), "--output", str(DEST)], check=True)
    build_archive(DEST/"experiment-code-and-protocols.zip")
    css="""
    *{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;color:#182e39;background:#fff;margin:0}
    main{max-width:1120px;margin:0 auto;padding:48px 38px 70px}h1,h2,h3{line-height:1.16;letter-spacing:-.02em}
    h1{font-size:clamp(34px,5vw,56px);max-width:900px;margin:.3em 0}h2{font-size:29px;margin-top:45px}
    p{max-width:88ch}a{color:#16607c}.meta{color:#526773}.table{overflow-x:auto}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;margin:8px 0 14px}
    th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #dbe2e5;white-space:nowrap}
    th{background:#edf4f6;font-weight:650}td:first-child,th:first-child{text-align:left}img{width:100%;height:auto}
    details{margin:1em 0}summary{cursor:pointer;color:#205775}figure{margin:20px 0}figcaption{font-size:14px;color:#51636d}
    nav{display:flex;flex-wrap:wrap;gap:15px;margin:24px 0}section{scroll-margin-top:14px}
    @media print{main{padding:0}nav,details{display:none}figure,tr{break-inside:avoid}h2{break-after:avoid}}
    """
    h=['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Whisper adaptation and forgetting</title><style>'+css+'</style></head><body><main>',
       '<div class="meta">CMU 18-781 · Whisper-small · L2-ARCTIC and LibriSpeech</div><h1>Accent adaptation and forgetting</h1>',
       '<p>How much does adaptation improve recognition of accented English on new speakers and prompts, and how much source accuracy does it cost? These experiments measure both outcomes on the same recordings. WER is the total word substitutions, deletions and insertions divided by the total reference words. Lower is better.</p>',
       '<nav>'+''.join(link("#"+k,v) for k,v in [("scaling","Scale confirmation"),("replay","Source replay"),("amount","Data amount"),("sequence","Sequential adaptation"),("cost","Training cost"),("files","Evidence")])+'</nav>',
       '<section id="scaling"><h2>Fixed scales across three training seeds</h2><p>Seed 18781 selected a global multiplier of 0.5 and grouped multipliers of (1, 0, 1) for encoder self-attention, decoder self-attention and decoder cross-attention. The scales stayed fixed for seeds 18782 and 18783. Both policies use the same L2-validation-selected checkpoint within each seed. The source budget allows up to 0.25 percentage points of WER degradation on each LibriSpeech split.</p>']
    held=conf["splits"]["test"]
    diffs=[held[str(seed)][T[0]]["contrasts"]["grouped_minus_global"] for seed in (18781,18782,18783)]
    favorable=sum(c["wer_difference_pp"]<0 for c in diffs)
    excludes=sum(c["percentile_ci95_pp"][1]<0 for c in diffs)
    source_pass=sum(sets[d]["source_budget_overrun_pp"][policy]==0 for sets in held.values() for d in T[1:] for policy in ("global","grouped"))
    assert favorable==3 and excludes==2
    h.append(f"<p>Grouped scaling lowered held-out L2 WER in all three seeds. The paired 95% interval excluded zero in two of the three. Across the two source sets and both policies, {source_pass} of 12 held-out comparisons met the budget.</p>")
    pilot_result=read(PILOT/"pilot_results.json")
    sensitivity=pilot_result["selection"]
    assert all(v==sensitivity["0.25"] for v in sensitivity.values())
    h.append('<p>The pilot selected the same two settings at source budgets of +0.10, +0.25 and +0.50 points. On the six held-out L2 speakers, mean WER across the three seeds was '+f(sum(v[T[0]]["wer_percent"]["global"] for v in held.values())/3)+'% for global scaling and '+f(sum(v[T[0]]["wer_percent"]["grouped"] for v in held.values())/3)+'% for grouped scaling. Global scaling gave lower LibriSpeech test-other WER in every seed. '+link("data/pilot_report.html","Pilot development trade-off plot and selected policies")+'.</p>')
    rows=[]
    for seed,sets in conf["splits"]["test"].items():
        for policy in ("base","global","grouped"):
            if seed!="18781" and policy=="base":continue
            w=[sets[d]["wer_percent"][policy] for d in T]
            compared=[w[i]-sets[d]["wer_percent"]["base"] for i,d in enumerate(T)]
            rows.append(["Whisper-small" if policy=="base" else seed+" "+policy,*map(f,w),*map(delta,compared[1:])])
    h.append(tab(["Test policy","L2 WER %","LS clean %","LS other %","Clean change (pp)","Other change (pp)"],rows))
    rows=[]
    for seed,sets in conf["splits"]["test"].items():
        c=sets[T[0]]["contrasts"]["grouped_minus_global"]
        rows.append([seed,conf["training"][seed]["best_step"],c["word_error_difference"],delta(c["wer_difference_pp"]),interval(c["percentile_ci95_pp"])])
    h.append(tab(["Seed","Selected update","Grouped − global errors","L2 difference (pp)","Paired 95% interval (pp)"],rows))
    h.append('<p>Intervals resample L2 prompts and condition on the six held-out speakers. LibriSpeech intervals resample speakers. Recording-level alignment, source budget overruns and per-speaker L2 results for all seeds are in the '+link('data/confirmation_results.json','confirmation data')+'.</p></section>')
    if enc_csv:
        with enc_csv[0].open(newline="") as fp:
            controlrows=list(csv.DictReader(fp))
        fitted={}
        for row in controlrows:
            if row["source"]=="archived" or row["split"]!="test" or row["dataset"] not in T:continue
            fitted.setdefault(row["method"],{})[row["dataset"]]=float(row["wer_percent"])
        relevant={"base":"Whisper-small","r6_refit":"Encoder R6, rank 8 with feed-forward updates",
             "encoder_attention":"Encoder attention only, rank 32","joint_native":"Joint attention, rank 32, full strength",
             "global":"Joint attention, global scaling","grouped":"Joint attention, grouped scaling"}
        controltable=[[v,*[f(fitted[k][d]) for d in T]] for k,v in relevant.items() if k in fitted and len(fitted[k])==3]
        h.append('<h3>Encoder-only controls</h3><p>The fresh R6 fit measures the historical rank-8 recipe under this evaluation protocol. The rank-32 encoder attention arm and unscaled rank-32 joint arm use matched attention training settings. The native joint model and encoder attention control differed by only 0.022 points on L2 test in this seed, while joint training raised test-other WER by 0.541 points relative to the encoder control. Their difference includes the extra capacity of the decoder projections.</p>'+tab(["Seed 18781","L2 test %","LS test-clean %","LS test-other %"],controltable))
    h.append('<section id="replay"><h2>Does source replay help an encoder adapter?</h2><p>Both arms used the same 16 target recordings per update for 1,764 updates. The replay arm added four recordings from a 1,000-recording LibriSpeech training buffer and used loss weights of 0.8 for target and 0.2 for source. Only encoder adapter parameters were trainable. The team implementation also inserts frozen, randomly initialized decoder adapters, so its step-zero model can differ from bare Whisper. Both arms used identical initialization and selected their checkpoint on L2 validation. Each source change is measured against a base decoded in the same AdapterHub environment.</p>')
    rows=[]
    for ds in D+T:
        r=replay["wer"][ds];w=r["wer_percent"]
        rows.append([ds,*[f(w[m]) for m in ("base","A0","A1")],delta(r["A1_minus_A0_pp"])])
    held_replay=[replay["wer"][d]["A1_minus_A0_pp"] for d in T]
    h.append(f'<p>The replay-minus-control WER differences on held-out speech were {delta(held_replay[0])} points on L2, {delta(held_replay[1])} on test-clean and {delta(held_replay[2])} on test-other. LibriSpeech replay transcripts were uppercase, whereas target transcripts were sentence case. Scoring normalizes case. The paired experiment establishes the effect of this complete replay recipe. Isolating transcript formatting would require another controlled training experiment.</p>')
    h.append(tab(["Dataset","Base WER %","Target only %","With replay %","Replay − target only (pp)"],rows))
    history = {}
    for arm in ("A0","A1"):
        events = [json.loads(line) for line in (RUN/("paired_"+arm)/"log.jsonl").read_text().splitlines()]
        history[arm] = {event["step"]:event for event in events if "val_wer" in event}
    assert history["A0"].keys()==history["A1"].keys()
    paired_steps = []
    for step in sorted(history["A0"]):
        a0, a1 = history["A0"][step], history["A1"][step]
        paired_steps.append([step, f(a0["val_wer"]), f(a1["val_wer"]), f(a0["src_dev_wer"]), f(a1["src_dev_wer"])])
    h.append('<details><summary>Compare both arms at the same optimizer update</summary><p>These training-time measurements cover the full L2 validation set and a fixed 500-recording LibriSpeech dev-clean monitor. The table above uses the unified evaluator on complete splits.</p>'+tab(["Update","L2 without replay %","L2 with replay %","Source without replay %","Source with replay %"], paired_steps)+'</details></section>')
    h.append('<section id="amount"><h2>Does the ranking change with target data?</h2><p>The 940-, 2,824- and 9,411-recording subsets are nested within training speaker. Each new fit starts from the same pretrained model. All four methods share a fresh baseline and a 424-token evaluation cap to accommodate the soft prompt. Rankings use development data. The tables include each method’s subsequent held-out scores. The joint LoRA arm uses the full-strength adapter at each data fraction. The scale-confirmation study above evaluates its calibrated variants.</p>')
    h.append(tab(["Target fraction","All methods by L2 development WER","Eligible methods by L2 WER"],[[pct+"%",", ".join(NAMES[n] for n in r["all_methods_ranked_by_L2_dev"]),", ".join(NAMES[n] for n in r["budget_eligible_rank"]) or "None"] for pct,r in amount["development_selection"].items()]))
    selected_names = [amount["development_selection"][str(p)]["selected"] for p in (10,30,100)]
    assert selected_names==["lora"]*3
    champions = sorted((row for row in amount["measurements"] if row["method"]=="lora"),key=lambda v:v["fraction_percent"])
    dev_scores = ", ".join(f(row["dev"]["wer_percent"][D[0]])+"%" for row in champions)
    test_scores = ", ".join(f(row["test"]["wer_percent"][T[0]])+"%" for row in champions)
    passed = [str(row["fraction_percent"])+"%" for row in champions if row["test"]["eligible"]]
    held_budget = ("It met both held-out source limits at "+", ".join(passed)+".") if passed else "It crossed a held-out source limit at each data fraction."
    h.append(f"<p>Full-strength joint LoRA won under the development retention rule at all three data fractions. Its L2 development WER was {dev_scores}, respectively. Its held-out L2 WER was {test_scores}. {held_budget} Full fine-tuning had the lowest target development WER at 10% data but crossed the dev-other limit. At 100% it had the highest target development WER of the four methods. In held-out scoring at 100%, full-strength LoRA exceeded the test-other limit by 0.130 points. The soft prompt was the only one of the four to meet both source limits at that fraction, with 13.803% L2 WER.</p>")
    h.append('<figure><img src="data-amount.png" alt="Lines show held-out WER changes over the three nested training fractions"><figcaption>Changes are relative to each matched base. Negative values indicate improvements. The dashed line marks the source-retention limit.</figcaption></figure>')
    rows=[]
    for r in amount["measurements"]:
        rows.append([str(r["fraction_percent"])+"%",NAMES[r["method"]],*[f(r["test"]["wer_percent"][d]) for d in T],
                     "Yes" if r["dev"]["eligible"] else "No","Yes" if r["test"]["eligible"] else "No"])
    h.append(tab(["Fraction","Method","L2 test %","LS test-clean %","LS test-other %","Dev in budget","Test in budget"],rows))
    h.append('<p>At 10% data the soft prompt sometimes generated long, repetitive transcriptions. Five test-clean recordings reached the cap and accounted for 1,816 of the 2,313 extra word errors versus base. Six capped test-other recordings accounted for 1,448 of 2,020 extra errors. The reported WER includes every recording. '+link("data/generation_cap_diagnostic.json","Paired generation-cap diagnostic")+'.</p></section>')
    if ranking is not None:
        titles = {"lora":"LoRA","sft":"Full FT","adapter":"Adapter","prompt":"Prompt Tuning"}
        held_ranks = ranking["rankings"]["test"]
        rank_string = lambda tag: " → ".join(titles[m] for m in held_ranks[tag]["rank_by_l2"])
        h.append('<section id="method-ranking"><h2>Does sequential adaptation change the four-method ranking?</h2><p>On held-out L2 speech, the 100% pooled order was <b>'+rank_string("pooled_100")+'</b>. After three sequential accent groups it was <b>'+rank_string("stage_3")+'</b>. The methods used a common 424-token inference limit. '+link("sequential-method-ranking.html","Stage trajectories, source retention and paired uncertainty")+'.</p></section>')
    h.append('<section id="sequence"><h2>Continual-learning strategies across three accent groups</h2><p>Each model learned Arabic/Hindi, Korean/Mandarin, and Spanish/Vietnamese in sequence. At each stage, the incoming model and epoch-end candidates were compared on the current group’s development recordings. All methods retained the previous deployed weights as their starting point. Each stage was scored on every accent group and both LibriSpeech conditions. The first LoRA and weight-averaging arms share the same first-stage fit.</p>')
    h.append('<p>Weight averaging used scheduled fractions of one half, one third and one quarter of the new effective weight update. At stage three, the incoming model had the best current-group validation WER, so the deployed weights remained at their stage-two values. Continual SSVD recomputed the singular decomposition at every stage, learned first-order approximate rotations in the bottom 40% of singular directions, and merged stage updates with factors 1, one half and one third. The offline replay experiment reconstructed a rehearsal set of 1,000 recordings at each boundary, with equal quotas for source and each earlier accent group. The stored earlier examples form nested subsets. Replay has access to stored speech. The other three arms receive current-stage speech for gradient updates. All four arms used the same 144 attention projections, learning rate 2×10<sup>−5</sup> and target batch of 16. '+link("https://arxiv.org/html/2606.09342v1","Continual SSVD method")+'.</p>')
    h.append('<figure><img src="accent-retention.png" alt="Test WER for three held-out accent pairs after each training stage"><figcaption>Each dotted vertical line marks when that accent pair was presented for training. An increase after that point indicates forgetting on that group.</figcaption></figure>')
    h.append('<p>After all three stages, plain LoRA had the lowest target WER, while weight averaging had the lowest WER on both LibriSpeech test sets. Mean earlier-group forgetting was negative for all four methods in this order. On average those groups had slightly lower WER at the end than immediately after their own training stage. The source-retention differences were larger. The per-stage table preserves individual group changes that the average can hide.</p>')
    final=[r for r in seq["rows"] if r["split"]=="test" and r["stage"]==3]
    h.append(tab(["Final model","L2 WER %","LS clean %","LS other %","Earlier groups’ mean forgetting (pp)"],[[NAMES[r["method"]],f(r["l2_wer"]),f(r["source_clean_wer"]),f(r["source_other_wer"]),delta(r["mean_previous_group_forgetting_pp"])] for r in final]))
    h.append('<h3>All accents presented together</h3><p>The additional pooled Continual SSVD fit uses the pilot’s data and checkpoint schedule. The effective-weight average of the pretrained and full-strength joint LoRA model is exactly the global 0.5 policy for this single task.</p>')
    h.append(tab(["Pooled model","L2 test %","LS test-clean %","LS test-other %"],[[label,*[f(seq["pooled_single_task"]["test_"+key]["wer"][d]) for d in T]] for key,label in [("base","Whisper-small"),("pooled_native_lora","Full-strength joint LoRA"),("pooled_fta","Averaged joint LoRA"),("cssvd_pooled","Continual SSVD")]])+'</section>')
    h.append('<section id="cost"><h2>Training cost</h2><p>All runs used the same RTX 5090. Peak memory is PyTorch peak allocated memory. The data-amount comparison used effective batch 16. Full fine-tuning used microbatches of 1 with 16 accumulation steps and checkpointed activations, soft prompts used 4 × 4, and LoRA and bottlenecks used 16 × 1. Peak memory therefore also reflects these implementations. Elapsed-time definitions follow each trainer. Data-efficiency results include per-fit optimization, decoding time, memory and selected updates in the underlying data.</p>')
    costs=[]
    for seed,r in conf["training"].items():
        costs.append(["Joint LoRA "+seed,r["steps_run"],"7,077,888",f'{r["train_time_sec"]/60:.1f}',f'{r["peak_gpu_mem_gib"]:.2f}'])
    for a,r in replay["training"].items():
        costs.append(["Encoder adapter "+a,r["steps_run"],f'{r["trainable_params"]:,}',f'{r["train_time_sec"]/60:.1f}',f'{r["peak_gpu_mem_gb"]:.2f}'])
    h.append(tab(["Fit","Optimizer updates","Trainable parameters","Optimization minutes","Peak GiB"],costs))
    resource_rows=[]
    for r in amount["measurements"]:
        a=r["fit"]; sec=a.get("trainer_seconds"); params=a.get("trainable_parameters")
        resource_rows.append([str(r["fraction_percent"])+"%", NAMES[r["method"]],a.get("updates"),
            "—" if params is None else f"{int(params):,}","—" if sec is None else f"{sec/60:.1f}",
            "—" if a.get("peak_allocation_gib") is None else f"{a['peak_allocation_gib']:.2f}",
            f"{(r['test']['decoding_seconds']+r['dev']['decoding_seconds'])/60:.1f}"])
    h.append('<details><summary>Resources for all 12 data-amount conditions</summary>'+tab(
        ["Fraction","Method","Updates","Trainable parameters","Trainer minutes","Peak GiB","Six-split decoding (min)"],resource_rows)+'</details>')
    sequence_costs=[]
    for method in STAGES:
        stages=[seq["training"][f"{method}/stage{stage}"] for stage in (1,2,3)]
        first=stages[0]
        seconds=sum(row["train_gpu_step_sec"] for row in stages)
        if first["shared_first_fit"]:
            seconds+=seq["training"]["lora/stage1"]["train_gpu_step_sec"]
        sequence_costs.append([NAMES[method],sum(row["updates"] for row in stages),f'{first["trainable_params"]:,}',
            f'{first["compact_trainable_bytes"]/2**20:.2f}', f"{seconds/60:.1f}",f'{max(row["peak_cuda_allocated_gib"] for row in stages):.2f}'])
    h.append('<details><summary>Resources for the three-stage sequence</summary>'+tab(
        ["Method","Updates across stages","Trainable parameters per fit","Compact weights (MiB)","Standalone optimization (min)","Peak GiB"],
        sequence_costs)+'</details>')
    h.append('<p>For sequential runs the JSON reports per-stage trainable bytes, synchronized step time (including replay preparation), wall time including validation and peak allocation. LoRA and weight averaging shared the first fit. Running weight averaging by itself would require the same first-stage training time as LoRA. Merged checkpoints hold complete inference weights. Averaging and replay require task-boundary decisions or stored examples during training. Each deployed model transcribes without an accent label.</p></section>')
    h.append('<section id="files"><h2>Evidence and scope</h2><p>The canonical L2-ARCTIC splits use 12 training, six validation and six test speakers, with disjoint prompts as well as speakers. Only one test speaker represents each accent. The earlier L4 experiments used 1,007 L2 validation and 1,011 L2 test recordings. The archived A100 bottleneck-adapter experiments used 1,008 and 1,032, respectively, with only 172 common test IDs. Their reported adapter gain is 1.852 points against the A100 base. The earlier L4 base provides a separate reference. Here each comparison uses freshly matched inputs and a matched base. The three scale-confirmation seeds assess optimization variability. The replay, data-amount and accent-order studies use one seed or one fixed order.</p>')
    h.append('<p>Whisper supplies the pretrained speech model. LoRA adds trainable low-rank updates to its frozen projections. Continual SSVD instead constrains where those updates can act in the singular basis. The target and source corpora capture read speech. The original proposal named Whisper-base. We used Whisper-small to compare these results with the team’s existing runs. '+link("https://arxiv.org/abs/2212.04356","Whisper")+' · '+link("https://arxiv.org/abs/2106.09685","LoRA")+' · '+link("https://psi.engr.tamu.edu/l2-arctic-corpus/","L2-ARCTIC")+' · '+link("https://www.openslr.org/12/","LibriSpeech")+'.</p>')
    h.append('<p>'+link('experiment-code-and-protocols.zip','Experiment scripts, frozen protocols and environment versions')+'. Full checkpoints and per-utterance predictions are retained under <code>/home/dfli/18781/whisper_joint_pilot/runs</code> in Ubuntu-Recovered.</p>')
    evidence=[("pilot_report.html","Pilot trade-off plot and pilot selection"),("confirmation_scores.csv","Three-seed WER and paired intervals"),("paired_results.json","Replay, exposure and paired intervals"),("data_efficiency.csv","Data-amount scores, checkpoint sizes and costs for all 12 fits"),("data_efficiency_report.md","Data-amount results and paired intervals for full fine-tuning versus LoRA"),("data_efficiency_results.json","Data-amount validation selections and held-out scores"),("sequential_wer.csv","Complete sequential trajectory"),("sequential_results.json","Paired sequence contrasts and training costs"),(controls_file.name,"Encoder-only controls and archived references")]
    h.append('<ul>'+''.join('<li>'+link('data/'+p,title)+'</li>' for p,title in evidence)+'</ul></section></main></body></html>')
    tmp=DEST/"report.tmp";tmp.write_text("\n".join(h),encoding="utf-8");tmp.replace(DEST/"report.html")
    print(DEST/"report.html",flush=True)

if __name__=="__main__":
    main()
