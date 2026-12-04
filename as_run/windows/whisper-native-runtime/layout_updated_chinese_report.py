"""Prepare full and stand-alone report pages for PDF rendering from measured results."""
from pathlib import Path
import argparse,sys,json,re
runtime=Path(__file__).resolve().parent
project=runtime/"project"
sys.path.insert(0,str(project/"scripts"))
from report_sequential_method_ranking import render, with_deployment_details
parser=argparse.ArgumentParser()
parser.add_argument("--original",type=Path,required=True)
parser.add_argument("--output-directory",type=Path,required=True)
args=parser.parse_args()
out=project/"runs/sequential-method-ranking-18781"
data=json.loads((out/"sequential_method_ranking.json").read_text(encoding="utf-8"))
audit=json.loads((out/"independent_prediction_audit.json").read_text(encoding="utf-8"))
assert data["status"]=="complete" and audit["status"]=="complete"
data=with_deployment_details(data,json.loads((out/"deployments.json").read_text(encoding="utf-8")))
core=re.search(r"<main>(.*)</main>",render(data,"zh",artifacts=False),re.DOTALL)[1]
title_start=core.index("<h1>")
a,b=core[title_start:].split('<section class="panel">')
b=b.removesuffix("</section>")
original=args.original.read_text(encoding="utf-8")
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
checks=audit["all_distinct_evaluations"]
b='<h1>方法差距与统计不确定性</h1>'+b+'<h2>跨环境复核</h2><p>混合训练与顺序训练的部署模型在同一 Windows CUDA 环境中评分。前述 WSL 实验和本比较的同一模型可能因运行环境而出现细微解码差异。独立核验覆盖 '+format(checks["raw_prediction_rows"],",")+' 条预测的参考文本、识别文本和词错误计数。</p>'
args.output_directory.mkdir(exist_ok=True,parents=True)
for full in (True,False):
 if full:
  pages=[renumber(v,i,7) for i,v in enumerate(articles[:4],1)]+[appendix(a,1,5,7),appendix(b,2,6,7),renumber(articles[4],7,7)]
 else:pages=[appendix(a,1,1,2),appendix(b,2,2,2)]
 doc=prefix+"".join(pages)+"</body></html>"
 (args.output_directory/("full.html" if full else "ranking.html")).write_text(doc,encoding="utf-8")
