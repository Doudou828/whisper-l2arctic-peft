"""Generate the Chinese one-page primary endpoint from the independent per-recording audit."""
from pathlib import Path
from io import StringIO
from datetime import date
import os,json,subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parent
data=json.loads((Path(os.environ["TEMP"])/"whisper18781-independent-target-primary.json").read_text(encoding="utf8"))
readout=json.loads((R/"project/runs/sequential-method-ranking-18781/primary_target_readout/primary_target_readout.json").read_text(encoding="utf8"))
order=data["rank"]["pooled"]
assert len(order)==4 and order==data["rank"]["sequential"] and not any(v["reversal"] for v in data["pairs"])
assert data["words"]==9027 and data["clusters"]==172 and data["draws"]==5000 and data["seed"]==18781
for k,v in readout.items():
 assert v["word_errors"]==data["scores"][k]["errors"] and v["utterances"]==1011 and v["words"]==9027
q=R/"pdf-review-primary";q.mkdir(exist_ok=True)
names={"lora":"LoRA","adapter":"Adapter","prompt":"Prompt Tuning","sft":"Full FT"}
study=R/"project/runs/sequential-method-ranking-18781"
registry=json.loads((study/"evaluation_paths.json").read_text(encoding="utf8"))
def test_metrics(entry):
 summary=json.loads((R/"project"/entry["test"]/"summary.json").read_text(encoding="utf8"))
 assert summary["status"]=="complete"
 return summary["datasets"]
base=test_metrics(registry["base"])
sources=("libri_test_clean","libri_test_other")
source_deltas={}
for m in order:
 for regime,entry in (("pooled",registry["pooled"][m]),("sequential",registry["sequential"][m]["3"])):
  metrics=test_metrics(entry)
  source_deltas[regime,m]=[metrics[ds]["wer_percent"]-base[ds]["wer_percent"] for ds in sources]
  assert abs(metrics["l2_test_dual"]["wer_percent"]-data["scores"]["pooled_"+m if regime=="pooled" else m+"_stage3"]["wer"])<1e-9
eligible={regime:[m for m in order if max(source_deltas[regime,m])<=.25] for regime in ("pooled","sequential")}
assert eligible=={"pooled":["prompt"],"sequential":[]}
def stage_wer(method,stage):
 entry=registry["sequential"][method][str(stage)]
 if "test" not in entry and (method,stage)==("sft",2):
  fit=R/"project/runs/sequential_sft_prompt_18781/sft"
  a,b=[json.loads((fit/f"stage{i}/deployment.json").read_text(encoding="utf8")) for i in (2,3)]
  assert a["checkpoint"]==b["checkpoint"] and b["best_step"]==0
  entry=registry["sequential"]["sft"]["3"]
 path=(R/"project"/entry["test"] if "test" in entry else study/f"common_{method}_stage{stage}_test")/"l2_test_dual.metrics.json"
 if not path.exists():
  return None
 metric=json.loads(path.read_text(encoding="utf8"))
 assert metric["reference_words"]==9027
 return metric["wer_percent"]
orders={}
interim={}
for stage in (1,2):
 metrics={m:stage_wer(m,stage) for m in order}
 if all(v is not None for v in metrics.values()):
  orders[stage]=sorted(order,key=metrics.get)
  interim[stage]=metrics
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
</style><article><header><span>18-781　/　语音识别实验</span><span>"""+date.today().strftime("%Y 年 %m 月 %d 日")+"""</span></header>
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
page=q/"target.html";page.write_text(s,encoding="utf8");pdf=q/"target.pdf"
edge=Path(os.environ["ProgramFiles(x86)"])/"Microsoft/Edge/Application/msedge.exe"
subprocess.run([str(edge),"--headless=new","--disable-gpu","--no-first-run","--no-pdf-header-footer","--user-data-dir="+str(q/"edge-profile"),"--print-to-pdf="+str(pdf),page.as_uri()],capture_output=True,check=True,timeout=90)
subprocess.run(["pdftoppm","-r","96","-png",str(pdf),str(q/"target")],check=True)
info=subprocess.check_output(["pdfinfo",str(pdf)],text=True,encoding="utf8",errors="replace")
assert next(l.split()[-1] for l in info.splitlines() if l.startswith("Pages:"))=="1"
print(pdf)
