"""Render the two published Chinese reports from their verified aggregate scores."""
import argparse
from datetime import date
from io import StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INPUTS = Path(__file__).resolve().parent / "inputs"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from report_sequential_method_ranking import render

def full_report_html(data):
    core=re.search(r"<main>(.*)</main>",render(data,"zh",artifacts=False),re.DOTALL)[1]
    title_start=core.index("<h1>")
    a,b=core[title_start:].split('<section class="panel">')
    b=b.removesuffix("</section>")
    original=(INPUTS/"original_five_pages.html").read_text(encoding="utf-8")
    prefix,rest=original.split("<article>",1)
    articles=re.findall(r"<article>.*?</article>","<article>"+rest,re.DOTALL)
    assert len(articles)==5
    # Preserve the WSL measurements on their original pages and distinguish the
    # four training families that were decoded again in the common Windows runtime.
    articles[0]=articles[0].replace("<aside>主要发现</aside>","<aside>主要发现　·　四种方法的顺序适配结果见第 5–6 页</aside>")
    articles[3]=articles[3].replace("<aside>顺序学习</aside>","<aside>顺序学习 · 持续学习策略</aside>").replace(
        "连续学习三组口音后，保留了什么？","四种持续学习策略如何保留口音识别能力？")
    articles[4]=articles[4].replace(
        "所有实验均在 Ubuntu-Recovered 的 WSL 环境中运行，使用一张 NVIDIA RTX 5090。以下信息用于理解训练成本、复现实验及界定结论。",
        "前四页的实验在 WSL 中运行。新增的四种微调方法比较使用同一张 RTX 5090，在 WSL 或 Windows 上训练，再用同一 Windows 环境评分。").replace(
        "归档核验覆盖 565,208 条预测。","原实验归档核验覆盖 565,208 条预测。新增比较的独立核验见第 6 页。")
    # The supplement uses only the measured common-runtime tables, with the same
    # type and page grid used for the original five pages.
    style="""
    .supplement h1{font-size:21pt;margin:2mm 0 3mm}
    .supplement h2{font-size:13pt;margin:4mm 0 1.5mm}
    .supplement p{font-size:9.3pt;line-height:1.55;margin:1.7mm 0}
    .supplement .caption{font-size:8.2pt;color:#4a626a;line-height:1.45}
    .supplement table{font-size:8.8pt;line-height:1.3;width:100%;border-collapse:collapse}
    .supplement table td,.supplement table th{padding:1.25mm 1.4mm;text-align:right}
    .supplement table td:first-child,.supplement table th:first-child{text-align:left}
    .supplement table th{background:#e4f0f0;color:#204a52}
    .supplement .call{background:#e4f2ef;border-left:3px solid #207e79;padding:2.8mm 4mm;line-height:1.54;margin:3mm 0;font-size:10.4pt}
    """
    prefix=prefix.replace("</style>",style+"</style>")
    def foot(num,total):return f"<footer><span>Whisper-small　·　L2-ARCTIC / LibriSpeech</span><span>{num} / {total}</span></footer>"
    header='<div class="head"><span>18-781　/　语音识别实验</span><span>2026 年 11 月</span></div>'
    def appendix(body,part,num,total):
     return '<article class="supplement">'+header+'<aside>顺序适配 · 四种微调方法</aside>'+body+foot(num,total)+'</article>'
    def renumber(doc,num,total):
     return re.sub(r"<footer>.*?</footer>",foot(num,total),doc,flags=re.DOTALL)
    checks=data["verification"]
    b='<h1>方法差距与统计不确定性</h1>'+b+'<h2>跨环境复核</h2><p>混合训练与顺序训练的部署模型在同一 Windows CUDA 环境中评分。前述 WSL 实验和本比较的同一模型可能因运行环境而出现细微解码差异。独立核验覆盖 '+format(checks["raw_prediction_rows"],",")+' 条预测的参考文本、识别文本和词错误计数。</p>'
    pages = [renumber(article, i, 7) for i, article in enumerate(articles[:4], 1)]
    pages.extend([appendix(a, 1, 5, 7), appendix(b, 2, 6, 7), renumber(articles[4], 7, 7)])
    return prefix + "".join(pages) + "</body></html>"


def primary_report_html(results, report_date):
    data = results["primary"]
    order = data["rank"]["pooled"]
    assert order == data["rank"]["sequential"] and not any(v["reversal"] for v in data["pairs"])
    assert (data["words"], data["clusters"], data["draws"], data["seed"]) == (9027, 172, 5000, 18781)
    names = {"lora": "LoRA", "adapter": "Adapter", "prompt": "Prompt Tuning", "sft": "Full FT"}
    records = {(row["regime"], row["stage"], row["method"]): row for row in results["measurements"] if row["split"] == "test"}
    source_deltas = {}
    interim = {1: {}, 2: {}}
    for method in order:
        for regime, n in (("pooled", 0), ("sequential", 3)):
            row = records[regime, n, method]
            source_deltas[regime, method] = [row["ls_clean_minus_base_pp"], row["ls_other_minus_base_pp"]]
            early = data["scores"]["pooled_" + method if regime == "pooled" else method + "_stage3"]
            assert row["l2_word_errors"] == early["errors"] and abs(row["l2_wer_percent"] - early["wer"]) < 1e-9
        for stage, values in interim.items():
            values[method] = records["sequential", stage, method]["l2_wer_percent"]
    orders = {stage: sorted(values, key=values.get) for stage, values in interim.items()}
    eligible = {regime: [m for m in order if max(source_deltas[regime,m]) <= 0.25] for regime in ("pooled", "sequential")}
    assert eligible == {"pooled": ["prompt"], "sequential": []}
    assert orders=={1:["sft","lora","prompt","adapter"],2:["lora","prompt","adapter","sft"]}
    stage_text="第一阶段 Full FT 领先，第二阶段 LoRA 升至第一。第三阶段 Adapter 超过 Prompt Tuning。"
    source_text=(f"LibriSpeech 两个测试子集的 WER 增幅上限各为 0.25 个百分点。混合训练只有 Prompt Tuning 达标"
                 f"（clean {source_deltas['pooled','prompt'][0]:+.3f}，other {source_deltas['pooled','prompt'][1]:+.3f}）。"
                 f"顺序训练的四种方法均超出至少一项上限。最接近的 LoRA 在 other 上增加了 {source_deltas['sequential','lora'][1]:.3f} 个百分点。")
    fig,ax=plt.subplots(figsize=(6.75,1.77))
    fig.subplots_adjust(left=.155,right=.77,top=.95,bottom=.23)
    ax.axvline(0,color="#8199a3",ls=(0,(3,3)),lw=.9)
    for y,m in enumerate(order):
     value=data["within"][m];delta=value["pp"];lo,hi=value["ci"]; col="#187a79" if m!="sft" else "#36597c"
     ax.plot([lo,hi],[y,y],lw=2,color=col,solid_capstyle="round")
     ax.plot([lo,hi],[y,y],marker="|",linestyle="None",color=col,ms=6)
     ax.scatter([delta],[y],s=30,color=col,zorder=3)
     ax.text(1.018,y,f"[{lo:+.3f}, {hi:+.3f}]",transform=ax.get_yaxis_transform(),va="center",fontsize=8.4,color="#344e58",clip_on=False)
    ax.set_yticks(np.arange(4),labels=[names[m] for m in order],fontsize=8.5)
    ax.set_ylim(3.45,-.45);ax.set_xlim(-1.8,2.22);ax.set_xticks([-1.5,-1,-.5,0,.5,1,1.5,2])
    ax.tick_params(axis="x",labelsize=8,colors="#557079",length=0);ax.tick_params(axis="y",length=0,colors="#253f4a")
    ax.grid(axis="x",color="#e3eaeb",lw=.5);ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_visible(False)
    buf=StringIO();fig.savefig(buf,format="svg",transparent=True);plt.close(fig)
    svg=buf.getvalue();svg=svg[svg.index("<svg"):]
    rows=[]
    for i,m in enumerate(order,1):
     a,b=data["scores"]["pooled_"+m],data["scores"][m+"_stage3"];d=data["within"][m]
     vals=[a["wer"],interim[1][m],interim[2][m],b["wer"]]
     winners=[order[0],orders[1][0],orders[2][0],order[0]]
     cells="".join(f'<td class="{"win" if m==win else ""}">{value:.3f}</td>' for value,win in zip(vals,winners))
     rows.append(f'<tr><td>{names[m]}</td>'+cells+f'<td>{d["pp"]:+.3f}</td></tr>')
    s="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Whisper 顺序适配：四种方法的目标域排名</title><style>
    @page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#18333d;font-family:"Segoe UI","Microsoft YaHei",sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
    article{width:210mm;height:297mm;padding:14mm 16mm 14mm;position:relative}header,footer{display:flex;justify-content:space-between;color:#546d75;font-size:8.5pt}
    header{border-bottom:1px solid #acc7c8;padding-bottom:2mm}footer{position:absolute;bottom:10mm;left:16mm;right:16mm;border-top:1px solid #acc7c8;padding-top:2mm}
    aside{margin-top:6mm;color:#156b71;font-weight:700;font-size:10pt;letter-spacing:.11em}h1{font-size:24pt;line-height:1.25;margin:2mm 0 3mm}
    h2{font-size:14pt;line-height:1.3;margin:4mm 0 1.6mm}p{font-size:10.4pt;line-height:1.55;margin:1.5mm 0}.hero{background:#e6f1f0;border-left:3px solid #267c77;font-size:14pt;font-weight:650;padding:3mm 4mm;margin:3.5mm 0}
    table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:9.7pt}td,th{border-bottom:1px solid #d5e1e1;padding:2mm 1.8mm;text-align:right}
    th{background:#e5f0f0;color:#214953}td:first-child,th:first-child{text-align:left}.win{color:#116b68;font-weight:bold}.caption{font-size:8.6pt;line-height:1.48;color:#526970}
    svg{display:block;width:100%;height:auto}.plot{margin-top:1mm}.key{font-size:9.2pt}
    </style><article><header><span>18-781　/　语音识别实验</span><span>"""+report_date.strftime("%Y 年 %m 月 %d 日")+"""</span></header>
    <aside>主要终点 · L2-ARCTIC 留出测试集</aside><h1>顺序适配改变了四种方法的排名吗？</h1>
    <p>训练过程中名次发生了变化。三阶段结束时，按词错误率（WER）从低到高，最终排名与混合训练相同。</p>
    <div class="hero">LoRA　→　Adapter　→　Prompt Tuning　→　Full FT</div>
    <p class="caption">"""+stage_text+"""</p>
    <h2>同一组 1,011 条测试录音的词错误率（%）</h2>
    <table><thead><tr><th>微调方法</th><th>混合训练</th><th>阶段 1</th><th>阶段 2</th><th>阶段 3</th><th>最终变化（百分点）</th></tr></thead><tbody>"""+''.join(rows)+"""</tbody></table>
    <p class="caption">每列加粗值为最低 WER，分母均为 9,027 个参考词。变化以阶段 3 减混合训练计算。解码统一使用 Windows CUDA、FP16、批量 32、贪心搜索及 424 个新词元上限。</p>
    <h2>同一方法从混合转为顺序训练，WER 变化多少？</h2><p class="caption">横轴单位为百分点。点为实测变化，线段为按朗读句子进行 5,000 次配对自助抽样所得的 95% 区间。</p>
    <div class="plot">"""+svg+"""</div>
    <p>Full FT 少了 66 个词错误，与 Prompt Tuning 的差距从 1.761 缩小到 0.354 个百分点。顺序训练下这两种方法的差距区间为 [−1.055, +1.635] 个百分点，样本无法明确区分二者。</p>
    <h2>加上源域保持条件，哪些方法达标？</h2><p class="key">"""+source_text+"""</p>
    <h2>实验范围</h2><p class="key">四种方法都使用 Whisper-small 和同一组 9,411 条训练录音。顺序训练依次使用母语为阿拉伯语／印地语、韩语／普通话、西班牙语／越南语的说话人，每阶段训练三轮，并用当前组的开发集选择检查点。</p>
    <p class="key">本次使用一个训练种子和一种口音顺序。区间基于 172 个朗读句子，固定六位测试说话人。两两比较为逐项区间，未做多重比较校正。</p>
    <footer><span>Whisper-small　·　L2-ARCTIC</span><span>1 / 1</span></footer></article></html>"""
    return s


def find_browser(requested):
    if requested:
        return str(Path(requested).expanduser().resolve(strict=True))
    for name in ("msedge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        binary = shutil.which(name)
        if binary:
            return binary
    for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if location := os.getenv(var):
            for relative in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
                candidate = Path(location) / relative
                if candidate.is_file():
                    return str(candidate)
    raise SystemExit("Specify --browser with the path to a Chromium-based browser.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--browser", help="Path to Chromium, Chrome or Edge")
    parser.add_argument("--html-only", action="store_true")
    args = parser.parse_args()
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = json.loads((INPUTS / "measurements.json").read_text(encoding="utf-8"))
    provenance = json.loads((INPUTS / "provenance.json").read_text(encoding="utf-8"))
    reports = {
        "Whisper_Sequential_Method_Ranking_ZH": (primary_report_html(results, date.fromisoformat(provenance["report_date"])), 1),
        "Whisper_Accent_Adaptation_Results_ZH": (full_report_html(results), 7),
    }
    for name, (markup, count) in reports.items():
        html = out / f"{name}.html"
        html.write_text(markup, encoding="utf-8")
        if args.html_only:
            print(html)
            continue
        from pypdf import PdfReader
        browser = find_browser(args.browser)
        with TemporaryDirectory(prefix="whisper-report-", ignore_cleanup_errors=True) as scratch:
            scratch = Path(scratch)
            pdf = scratch / "report.pdf"
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run",
                            "--no-pdf-header-footer", "--user-data-dir=" + str(scratch / "browser"),
                            "--print-to-pdf=" + str(pdf), html.as_uri()], check=True, timeout=90,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            reader = PdfReader(str(pdf))
            if len(reader.pages) != count:
                raise ValueError(f"{name}: expected {count} pages, got {len(reader.pages)}")
            text = "".join(page.extract_text() or "" for page in reader.pages)
            for expected in ("12.939", "13.260", "14.246", "14.490", "14.844"):
                if expected not in text:
                    raise ValueError(f"{name}: missing published value {expected}")
            shutil.copyfile(pdf, out / f"{name}.pdf")
        print(out / f"{name}.pdf")


if __name__ == "__main__":
    main()
