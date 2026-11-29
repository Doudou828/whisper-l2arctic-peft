"""Build English and Chinese reports for the pooled versus sequential method ranking."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/sequential-method-ranking-18781"
METHODS = ("lora", "adapter", "prompt", "sft")
NAMES = {"en": dict(lora="LoRA", adapter="Adapter", prompt="Prompt Tuning", sft="Full FT"),
         "zh": dict(lora="LoRA", adapter="Adapter", prompt="Prompt Tuning", sft="Full FT")}
CSS = """
@page{size:A4;margin:15mm}
*{box-sizing:border-box}body{margin:0;background:#fff;color:#172f3b;font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1020px;margin:auto;padding:40px 30px}h1,h2{line-height:1.2}h1{font-size:36px}
h2{font-size:22px;margin:26px 0 9px}.tag,figcaption,.caption{color:#526a73}.tag{font-size:13px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}
th,td{border-bottom:1px solid #d6e2e3;text-align:right;padding:7px 8px}th{background:#e9f2f3}
th:first-child,td:first-child{text-align:left}a{color:#146776}.call{background:#e8f4f2;border-left:3px solid #267b7e;padding:12px 16px}
.caption{font-size:13px}.panel{margin-top:26px}.scroll{overflow-x:auto}
@media print{main{padding:0}h1{font-size:23pt}h2{font-size:14pt}body{font-size:10pt}table{font-size:9pt}tr{break-inside:avoid}h2{break-after:avoid}.panel{break-before:page}a{color:#164751}}
"""

def number(x):
    return f"{x:.3f}"


def signed(x):
    return f"{x:+.3f}"


def table(headers, rows):
    def cells(values, tag):
        return "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
    return '<div class="scroll"><table><thead><tr>'+cells(headers,"th")+"</tr></thead><tbody>" + "".join(
        "<tr>"+cells(r,"td")+"</tr>" for r in rows)+"</tbody></table></div>"


def with_deployment_details(data, deployments):
    """Attach receipt-derived selection diagnostics without changing scored measurements."""
    sft = (deployments or {}).get("sft", {}).get("3", {})
    if "best_step" in sft:
        if sft["best_step"] == 0 and sft["incoming_weights_sha256"] != sft["deployed_weights_sha256"]:
            raise ValueError("Stage-3 Full FT selected step zero but deployed different weights")
        data = {**data, "full_ft_stage3_step":sft["best_step"]}
    receipt = (deployments or {}).get("adapter", {}).get("3", {})
    check = receipt.get("validation_batch_check")
    if not check:
        return data
    choices = {}
    for batch, stored_step in check["best_step_by_batch"].items():
        candidates = sorted(receipt["validation"], key=lambda item: item["step"])
        minimum = min(row["by_batch"][batch] for row in candidates)
        tied = [row for row in candidates if row["by_batch"][batch] == minimum]
        if tied[0]["step"] != stored_step:
            raise ValueError(f"Stage-3 adapter receipt disagrees with validation at batch {batch}")
        choices[batch] = {"epoch":tied[0]["epoch"], "step":stored_step, "tied_epochs":[row["epoch"] for row in tied]}
    primary = str(receipt["validation_batch"])
    if choices[primary]["step"] != receipt["best_step"] or set(choices) != {"4","8","32"}:
        raise ValueError("Invalid stage-3 encoder-adapter selection diagnostics")
    detail = {"rows":check["group_rows"], "primary_batch":primary, "choices":choices}
    return {**data, "encoder_stage3_selection":detail}


def render(data, lang, artifacts=True):
    zh = lang == "zh"
    names = NAMES[lang]
    def t(en, cn):
        return cn if zh else en
    def order(values):
        return " → ".join(names[m] for m in values) or t("None","无")
    ranks=data["rankings"]
    pooled, final = ranks["test"]["pooled_100"], ranks["test"]["stage_3"]
    comparisons=data["pooled_vs_sequential_final"]["test"]
    measured={(r["split"],r["regime"],r["stage"],r["method"]):r for r in data["measurements"]}
    base = measured["test","base",0,"base"]
    title=t("Does sequential adaptation change the method ranking?","顺序适配是否改变四种方法的排名？")
    h=[f'<div class="tag">18-781 · Whisper-small · L2-ARCTIC / LibriSpeech</div><h1>{title}</h1>']
    claim=(t("After stage 3, the held-out L2 ranking differed from pooled training.","第三阶段结束后，L2 测试排名与混合训练不同。") if comparisons["all_rank_changed"]
           else t("After stage 3, the held-out L2 ranking matched pooled training.","第三阶段结束后，L2 测试排名与混合训练相同。"))
    if any(ranks["test"][f"stage_{stage}"]["rank_by_l2"] != final["rank_by_l2"] for stage in (1,2)):
        claim += t(" The order changed during training.","训练过程中名次发生过变化。")
    h.append(f'<div class="call"><b>{claim}</b><br>'+t("Pooled","混合训练")+"　"+order(pooled["rank_by_l2"])+"<br>"+t("Sequential, after stage 3","顺序训练，第三阶段后")+"　"+order(final["rank_by_l2"])+"</div>")
    h.append("<p>"+t("The four methods trained on the same 9,411 target recordings. The sequential curriculum introduced Arabic/Hindi, Korean/Mandarin and Spanish/Vietnamese L1 speakers in that order. Lower word error rate (WER) is better. Testing used the same 1,011 held-out L2 recordings, English normalizer, greedy decoder, FP16 batch of 32 and 424-token cap.",
    "四种方法使用同一组 9,411 条目标域英语录音。顺序训练依次引入母语为阿拉伯语／印地语、韩语／普通话、西班牙语／越南语的说话人。WER（词错误率）越低越好。测试统一使用 1,011 条留出 L2 录音、英语规范化、贪心解码、FP16、批量 32，以及 424 个生成词元的上限。")+"</p>")
    h.append("<h2>"+t("Final test results","最终测试结果")+"</h2>")
    rows=[]
    for m in pooled["rank_by_l2"]:
        a,b=measured["test","pooled",0,m],measured["test","sequential",3,m]
        rows.append([names[m],number(a["l2_wer_percent"]),number(b["l2_wer_percent"]),signed(b["l2_wer_percent"]-a["l2_wer_percent"]),number(b["ls_clean_wer_percent"]),number(b["ls_other_wer_percent"])])
    h.append(table([t("Method","方法"),t("Pooled L2 %","混合 L2 %"),t("Sequential L2 %","顺序 L2 %"),t("Change (pp)","变化（百分点）"),"LS clean %","LS other %"],rows))
    h.append('<p class="caption">'+t("The last two columns show the final sequential model. The unadapted baseline scored ","最后两列为顺序训练后的 LibriSpeech 测试 WER。原始模型在 L2、LS clean 和 LS other 上的 WER 依次为 ")+
             " / ".join(number(base[k])+"%" for k in ("l2_wer_percent","ls_clean_wer_percent","ls_other_wer_percent"))+t(" on L2, LS clean and LS other.", "。")+"</p>")
    dev_pooled = ranks["dev"]["pooled_100"]["rank_by_l2"]
    dev_final = ranks["dev"]["stage_3"]["rank_by_l2"]
    if dev_pooled != dev_final:
        h.append('<p class="caption">'+t("The development-set L2 order changed from ", "开发集上，混合训练按 L2 WER 的排名为 ")+
                 order(dev_pooled)+t(" under pooled training to ", "，顺序训练结束后为 ")+order(dev_final)+
                 t(" after sequential training.", "。")+"</p>")
    else:
        h.append('<p class="caption">'+t("Both regimes had the same development-set L2 order, ", "开发集上的两种训练方式也得到相同的 L2 排名，依次为 ")+order(dev_final)+t(".", "。")+"</p>")
    h.append("<h2>"+t("Source retention","源域保持能力")+"</h2>")
    h.append(table([t("Evaluation","比较方式"),t("Development rank within budget","开发集达标方法排序"),t("Test rank within budget","测试集达标方法排序")],
             [[t("Pooled","混合训练"),order(ranks['dev']['pooled_100']['rank_within_both_source_budgets']),order(pooled['rank_within_both_source_budgets'])],
              [t("Sequential","顺序训练"),order(ranks['dev']['stage_3']['rank_within_both_source_budgets']),order(final['rank_within_both_source_budgets'])]]))
    h.append('<p class="caption">'+t("Eligibility requires WER degradation of at most 0.25 percentage points on each LibriSpeech split versus base. The test ranking is descriptive. Checkpoint selection used current-group development data only.",
                                      "源域达标要求在两个 LibriSpeech 子集上相对基线的 WER 增幅各不超过 0.25 个百分点。测试集排名用于描述最终表现。顺序训练的检查点只由当前口音组的开发集选择。")+"</p>")
    h.append("<h2>"+t("Performance through the sequence","L2 测试 WER 的阶段变化")+"</h2>")
    rows=[]
    for m in METHODS:
        observations=[measured["test","sequential",i,m] for i in (1,2,3)]
        forget=observations[-1]["mean_previous_group_forgetting_pp"]
        rows.append([names[m],*[number(a["l2_wer_percent"]) for a in observations],signed(forget)])
    h.append(table([t("Method","方法"),t("Stage 1 %","阶段 1（%）"),t("Stage 2 %","阶段 2（%）"),t("Stage 3 %","阶段 3（%）"),t("Earlier-group forgetting (pp)","早期组遗忘（百分点）")],rows))
    first, second, last = (ranks["test"][f"stage_{i}"]["rank_by_l2"] for i in (1, 2, 3))
    if first == second == last:
        trajectory = t("The order held through all three stages.", "三个阶段的排名相同。")
    elif first == last:
        trajectory = t("Stage 3 returned to the stage-1 order.", "第三阶段恢复了第一阶段的排名。")
    elif second == last:
        trajectory = t("The stage-2 order persisted through stage 3.", "第二阶段的排名延续至第三阶段。")
    else:
        trajectory = t("Both earlier orders differed from the stage-3 order.", "前两个阶段的排名均与第三阶段不同。")
    h.append("<p>"+t("The stage-1 held-out L2 order was ","第一阶段后的 L2 测试排名为 ")+order(first)+
             t(". The stage-2 order was ","。第二阶段为 ")+order(second)+t(". ","。")+trajectory+"</p>")
    h.append('<p class="caption">'+t("Forgetting is the change from a group's WER immediately after its training stage to its WER at the final stage, averaged over the first two groups. Positive values indicate worsening.",
                                    "早期组遗忘指前两组各自在本组训练刚结束时至最终阶段的 WER 变化，取两组的简单平均。正数表示错误率上升。")+"</p>")
    h.append('<section class="panel"><h2>'+t("How certain are the relative changes?","方法间差距变化有多大？")+"</h2>")
    contrasts=[r for r in data["paired_contrasts"] if r["split"]=="test" and r["dataset"]=="l2_test_dual"]
    cm={(r["method_a"],r["method_b"],r["contrast"]):r for r in contrasts}
    pair_rows=[]
    for pair in comparisons["target_pairs"]:
        a,b=pair["method_a"],pair["method_b"]
        p=cm[a,b,"pooled_a_minus_b"];s=cm[a,b,"sequential_stage3_a_minus_b"];d=cm[a,b,"sequential_gap_minus_pooled_gap"]
        pair_rows.append([names[a]+" − "+names[b],signed(p["difference_pp"]),signed(s["difference_pp"]),signed(d["difference_pp"]),
                          f'[{signed(d["ci95_low_pp"])}, {signed(d["ci95_high_pp"])}]'])
    h.append(table([t("Method pair","方法对"),t("Pooled gap","混合差距"),t("Sequential gap","顺序差距"),t("Gap shift","差距变化"),t("95% interval for shift","变化的 95% 区间")],pair_rows))
    h.append("<p>"+t("All entries are absolute WER percentage points. A negative gap favors the first method. Each interval uses 5,000 paired bootstrap draws over prompts on the same six held-out speakers. The six intervals are pointwise and do not adjust for multiple comparisons.",
    "表中单位均为 WER 百分点。差距为第一种方法减第二种方法，负值有利于第一种方法。按朗读句子进行 5,000 次配对自助抽样，固定这六位测试说话人。六个区间分别计算，未作多重比较校正。")+"</p>")
    sensitivity=data["pooled_unadapted_candidate_sensitivity"]
    h.append("<h2>"+t("Checkpoint selection and scope","检查点选择与结论范围")+"</h2>")
    if data.get("full_ft_stage3_step") == 0:
        h.append("<p>"+t("Full FT selected update zero on third-stage validation. The deployed model kept its stage-2 weights after all three stage-3 epochs were evaluated.",
                         "全量微调在第三阶段评估了三个轮末候选。当前组开发集选中第 0 步，最终部署的权重与第二阶段相同。")+"</p>")
    diag = data.get("encoder_stage3_selection")
    if diag:
        batch, picks = diag["primary_batch"], diag["choices"]
        def selected(size):
            e, s = picks[size]["epoch"], picks[size]["step"]
            return t(f"epoch {e} (update {s})", f"第 {e} 轮（更新 {s}）")
        alternatives = sorted((b for b in picks if b!=batch),key=int)
        en = " and ".join(f"batch {b} would select {selected(b)}" for b in alternatives)
        cn = "，".join(f"批量 {b} 会选中{selected(b)}" for b in alternatives)
        evidence = (' <a href="data/sequential_method_deployments.json">'+t("Stage selections","各阶段选择记录")+"</a>") if artifacts else ""
        h.append("<p>"+t(f"For the stage-3 encoder adapter, the predeclared selection batch of {batch} chose {selected(batch)} on all {diag['rows']} Spanish/Vietnamese development recordings. On the same recordings, {en}.",
                         f"第三阶段的编码器适配器在全部 {diag['rows']} 条西班牙语／越南语组开发录音上，以预定批量 {batch} 选中{selected(batch)}。使用相同录音时，{cn}。")+evidence+"</p>")
    fallback = [names[m] for m,v in sensitivity["candidate_selected_by_method"].items() if v=="base"]
    fallback_text = (t("Unadapted Whisper was selected for ", "以下方法选中原始模型：")+
                     ", ".join(fallback)+t(". ", "。") if fallback else
                     t("All four methods retained their trained models. ", "四种方法均保留各自训练后的模型。"))
    h.append("<p>"+t("Each sequential stage compared its incoming model and three epoch-end candidates on current-group validation, taking the earliest minimum. The pooled results use the four original full-data recipes. A sensitivity check also allowed unadapted Whisper when its L2 development WER matched or improved on the trained model. ",
                     "每个顺序阶段用当前组开发集比较输入模型和三个轮末检查点，平局取较早者。混合训练采用原有四种全量方案。敏感性检查额外允许在原始 Whisper 的 L2 开发 WER 相同或更低时选择原始模型。")+
             fallback_text+t("The resulting pooled test order was ","此时混合训练的测试排名为 ")+order(sensitivity["rankings"]["test"]["rank_by_l2"])+t(".","。")+"</p>")
    h.append("<p>"+t("One training seed and one accent order were evaluated, with one test speaker per accent. The comparison includes each recipe's learning rate, optimizer restarts and checkpoint schedule. Attributing observed WER differences solely to data order would require an independently controlled schedule and additional orders.",
    "本实验使用一个主种子和一种口音顺序，每种口音只有一位测试说话人。对比同时包含各训练方案的学习率、优化器重置和检查点选择安排。若要将差异单独归因于数据顺序，还需对齐训练日程并测试更多顺序。")+"</p>")
    if artifacts:
        h.append('<p><a href="data/sequential_method_scores.csv">'+t("Stage-level scores","各阶段完整分数")+'</a> · <a href="data/sequential_method_groups.csv">'+t("Accent group scores","各口音组分数")+'</a> · <a href="data/sequential_method_paired.csv">'+t("Paired intervals","配对区间")+'</a></p>')
    return ("<!doctype html><html lang='"+("zh-CN" if zh else "en")+"'><head><meta charset='utf-8'><title>"+title+
            "</title><style>"+CSS+"</style></head><body><main>"+"".join(h)+"</section></main></body></html>")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"Whisper_Proposal_Results")
    a=parser.parse_args()
    data=json.loads((OUT/"sequential_method_ranking.json").read_text())
    if data["status"]!="complete":
        raise SystemExit("Ranking analysis is incomplete.")
    a.output.mkdir(exist_ok=True,parents=True)
    dest=a.output/"data"
    dest.mkdir(exist_ok=True)
    deployments=OUT/"deployments.json"
    if deployments.is_file():
        data=with_deployment_details(data,json.loads(deployments.read_text(encoding="utf-8")))
        shutil.copyfile(deployments,dest/"sequential_method_deployments.json")
    for file in [*OUT.glob("sequential_method*.csv"),OUT/"sequential_method_ranking.json"]:
        shutil.copyfile(file,dest/file.name)
    shutil.copyfile(OUT/"frozen_protocol.json",dest/"protocol-sequential-method-ranking.json")
    for lang in ("en","zh"):
        file=a.output/("sequential-method-ranking"+("-zh" if lang=="zh" else "")+".html")
        temp=file.with_suffix(".tmp")
        temp.write_text(render(data,lang),encoding="utf-8")
        temp.replace(file)
    print(a.output/"sequential-method-ranking.html")


if __name__=="__main__":
    main()
