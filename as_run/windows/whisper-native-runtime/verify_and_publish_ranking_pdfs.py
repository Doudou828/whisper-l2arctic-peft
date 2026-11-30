from pathlib import Path
from pypdf import PdfReader
from shutil import copyfile
from datetime import datetime
import csv, json, hashlib
root=Path.cwd()
report=root/'Whisper_Proposal_Results'
data=report/'data'
s=json.loads((data/'sequential_method_ranking.json').read_bytes())
assert s['status']=='complete'
assert [len(s[k]) for k in ['measurements','accent_group_measurements','paired_contrasts']]==[34,102,132]
for filename,n in [('scores',34),('groups',102),('paired',132),('pooled_sensitivity',8)]:
 with (data/('sequential_method_'+filename+'.csv')).open(encoding='utf8',newline='') as f: assert len(list(csv.DictReader(f)))==n
primary=root/'output/pdf/Whisper_Sequential_Method_Ranking_ZH.pdf'
merged=root/'whisper-native-runtime/pdf-review/full.pdf'
small=PdfReader(primary); big=PdfReader(merged)
assert len(small.pages)==1 and len(big.pages)==7
single=small.pages[0].extract_text()
full=[page.extract_text() for page in big.pages]
for i,t in enumerate(full,1):
 assert f'{i} / 7' in t and len(t)>420,(i,t[-52:])
flat=lambda t: ''.join(t.split())
for p,i in [('四种方法的顺序适配结果',0),('源数据回放',1),('三档目标数据量',2),('四种持续学习策略',3),('前两个阶段的排名均与第三阶段不同',4),('210,304',5),('Whisper-base',6)]:
 assert flat(p) in flat(full[i]),(p,i)
for row in s['measurements']:
 if row['split']=='test' and row['method']!='base':
  v=f"{row['l2_wer_percent']:.3f}"
  assert v in single and v in full[4],(row['method'],row['stage'],v)
assert all(v in single for v in ('1,011','9,027','0.304','0.229'))
assert set(s['rankings']['test']['pooled_100']['rank_within_both_source_budgets'])=={'prompt'} and s['rankings']['test']['stage_3']['rank_within_both_source_budgets']==[]
for html in ['report.html','sequential-method-ranking.html','sequential-method-ranking-zh.html']:
 import re
 h=(report/html).read_text(encoding='utf8')
 if html=='report.html': assert 'id="method-ranking"' in h and 'stage-1 order was' in h
 for link in re.findall('href="([^"]+)"',h):
  if (link.startswith('data/sequential_method') or link.startswith('sequential-method-ranking')): assert (report/link).is_file(),link
final=root/'output/pdf/Whisper_Accent_Adaptation_Results_ZH.pdf'
tmp=final.with_suffix('.verified')
copyfile(merged,tmp);assert tmp.read_bytes()==merged.read_bytes();tmp.replace(final)
for path in [primary,final]:
 print(path.name,len(PdfReader(path).pages),path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
