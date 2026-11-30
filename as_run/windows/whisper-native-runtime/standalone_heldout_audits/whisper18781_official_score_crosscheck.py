from pathlib import Path
import json,math,tempfile,time
area=Path('whisper-native-runtime/project/runs/sequential-method-ranking-18781')
official=area/'sequential_method_ranking.json'
while not official.is_file():time.sleep(30)
load=lambda p:json.loads(p.read_bytes())
tmp=Path(tempfile.gettempdir());p=load(tmp/'whisper18781-independent-target-primary.json');s=load(tmp/'whisper18781-independent-source-formal.json');r=load(official)
assert r['bootstrap_draws']==5000 and r['bootstrap_seed']==18781 and r['source_budget_pp']==0.25
def eq(a,b):assert abs(a-b)<1e-9,(a,b)
N=0
for row in r['measurements']:
 if row['split']!='test' or not(row['regime']=='pooled' or row['regime']=='sequential' and row['stage']==3):continue
 m=row['method'];reg=row['regime']
 t=p['scores']['pooled_'+m if reg=='pooled' else m+'_stage3'];z=s['scores'][reg+'_'+m]
 eq(row['l2_word_errors'],t['errors']);eq(row['l2_wer_percent'],t['wer'])
 for name,tok in (('libri_test_clean','ls_clean'),('libri_test_other','ls_other')):
  g=z[name]
  eq(row[tok+'_word_errors'],g['errors']);eq(row[tok+'_wer_percent'],g['wer']);eq(row[tok+'_minus_base_pp'],g['minus_base']['pp'])
 assert row['eligible_on_this_split']==z['eligible_both_raw_deltas_at_most_0.25pp']
 N+=1
assert N==8,N
pairs={(x['a'],x['b']):x for x in p['pairs']}
clabels={'pooled_a_minus_b':'pooled','sequential_stage3_a_minus_b':'sequential','sequential_gap_minus_pooled_gap':'shift'}
K=0
for row in r['paired_contrasts']:
 if row['split']!='test':continue
 n,a,b,c=row['dataset'],row['method_a'],row['method_b'],row['contrast']
 if n=='l2_test_dual':
  u=p['within'][a] if c=='method_sequential_stage3_minus_pooled' else pairs[a,b][clabels[c]]
 elif c=='method_sequential_stage3_minus_pooled':
  u=s['sequential_minus_pooled'][a][n]
 else:continue
 eq(u['errors'],row['word_error_difference']);eq(u['pp'],row['difference_pp'])
 ci=u.get('ci',u.get('ci95'));eq(ci[0],row['ci95_low_pp']);eq(ci[1],row['ci95_high_pp'])
 K+=1
assert K==30,K
print('Published score audit agrees on every 8x3 test corpus point result/retention decision, 22 target paired contrasts and 8 source within-method paired contrasts including all interval bounds.',flush=True)
