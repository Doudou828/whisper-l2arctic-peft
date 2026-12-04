"""Add the verified four-family comparison to the existing project report."""
from pathlib import Path
import json,re
R=Path(__file__).resolve().parent
report=R.parent/"Whisper_Proposal_Results"
q=R/"project/runs/sequential-method-ranking-18781"
payload=json.loads((q/"sequential_method_ranking.json").read_text(encoding="utf8"))
assert payload["status"]=="complete"
for file in ("sequential-method-ranking.html","sequential-method-ranking-zh.html"):
 assert (report/file).is_file()
names=dict(sft="Full FT",lora="LoRA",adapter="Adapter",prompt="Prompt Tuning")
def rank(regime):return " → ".join(names[k] for k in payload["rankings"]["test"][regime]["rank_by_l2"])
summary=('<section id="method-ranking"><h2>Does sequential adaptation change the four-method ranking?</h2>'
 '<p>On the same 1,011 held-out L2 recordings, the 100% pooled order from lowest to highest WER was <strong>'+rank("pooled_100")+
 '</strong>. After the three accent groups, the sequential order was <strong>'+rank("stage_3")+
 '</strong>. The stage-1 order was '+rank("stage_1")+'. At stage 2 it was '+rank("stage_2")+
 '. This comparison uses Windows CUDA with the same 424-token cap for every checkpoint. Earlier tables retain their original WSL scores. Identical weights can yield slightly different greedy decodes across runtimes.</p>'
 '<p>The report includes WER for each method, paired uncertainty, earlier-accent forgetting and results under both LibriSpeech retention limits. '
 '<a href="sequential-method-ranking.html">Four-method comparison</a> · <a href="sequential-method-ranking-zh.html">中文结果</a></p></section>')
path=report/"report.html";s=path.read_text(encoding="utf8")
if '<section id="method-ranking">' in s:s=re.sub(r'<section id="method-ranking">.*?</section>',lambda _:summary,s,flags=re.S)
else:
 assert s.count('<section id="sequence">')==1
 s=s.replace('<section id="sequence">',summary+'<section id="sequence">')
s=s.replace('<a href="#sequence">Sequential adaptation</a>','<a href="#method-ranking">Method ranking</a><a href="#sequence">Continual strategies</a>')
s=s.replace('Retention across three accent groups</h2>','Continual-learning strategies across three accent groups</h2>')
s=s.replace('LoRA-based continual-learning strategies across three accent groups</h2>','Continual-learning strategies across three accent groups</h2>')
s=s.replace('All methods used effective batch 16. Full fine-tuning used microbatches of 1','In the original data-amount study, all methods used effective batch 16. Full fine-tuning used microbatches of 1')
s=s.replace('Full checkpoints and per-utterance predictions are retained under','The original WSL checkpoints and per-utterance predictions are retained under')
tmp=path.with_suffix(".update");tmp.write_text(s,encoding="utf8");tmp.replace(path)
print(path)
