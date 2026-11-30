"""Compare the same ten archived pooled/base decodes with their common-runtime reruns."""
from pathlib import Path
import hashlib, json
R=Path(__file__).resolve().parent/"project/runs"
old=R/"data_efficiency_18781"
new=R/"sequential-method-ranking-18781"
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def rows(p):
 result={}
 with p.open(encoding="utf-8") as stream:
  for line in stream:
   entry=json.loads(line)
   if entry["id"] in result:raise ValueError("Duplicate id")
   result[entry["id"]]=entry
 return result
results=[]
for key,label in {"base":"base","pooled_lora":"lora_100","pooled_sft":"sft_100","pooled_adapter":"bottleneck_100","pooled_prompt":"prompt_100"}.items():
 for split in ("dev","test"):
  archive=old/f"{split}_{label}"; repeat=new/f"common_{key}_{split}"
  if not (repeat/"summary.json").exists():continue
  a=read(archive/"summary.json");b=read(repeat/"summary.json")
  if b.get("status")!="complete":continue
  if a["protocol"]["manifests"]!=b["protocol"]["manifests"]:raise ValueError(key)
  for dataset in a["datasets"]:
   x=rows(archive/(dataset+".predictions.jsonl"));y=rows(repeat/(dataset+".predictions.jsonl"))
   if x.keys()!=y.keys() or any(x[i]["reference_normalized"]!=y[i]["reference_normalized"] for i in x):raise ValueError("Unmatched records")
   def changed(field):return sum(x[i][field]!=y[i][field] for i in x)
   aw=a["datasets"][dataset]["wer_percent"];bw=b["datasets"][dataset]["wer_percent"]
   results.append(dict(condition=key,split=split,dataset=dataset,rows=len(x),normalized_hypotheses_changed=changed("hypothesis_normalized"),
         original_wer_percent=aw,common_runtime_wer_percent=bw,delta_pp=bw-aw))
out={"complete":len(results)==30,"dataset_decodes":len(results),"paired_predictions":sum(x["rows"] for x in results),
 "normalized_hypotheses_changed":sum(x["normalized_hypotheses_changed"] for x in results),"comparisons":results}
temporary=new/"archived_pooled_redecode_audit.tmp"
temporary.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
temporary.replace(new/"archived_pooled_redecode_audit.json")
print({k:v for k,v in out.items() if k!="comparisons"})
