"""Independent speaker-paired held-out retention audit against frozen WSL manifests."""
from collections import Counter
from functools import lru_cache
from importlib.metadata import distribution
from itertools import combinations
from pathlib import Path
import hashlib,json,runpy,tempfile,time
import numpy as np
from rapidfuzz.distance import Levenshtein
ROOT=Path.cwd()/'whisper-native-runtime/project';OUT=ROOT/'runs/sequential-method-ranking-18781'
TMP=Path(tempfile.gettempdir())/'whisper18781-independent-source-formal.json'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
normalizer=runpy.run_path(str(distribution('transformers').locate_file('transformers/models/whisper/english_normalizer.py')))['EnglishTextNormalizer'](read(ROOT/'models/whisper-small/normalizer.json'))
norm=lru_cache(maxsize=120000)(lambda s:normalizer(s).strip())
M={'libri_test_clean':('manifest_librispeech_test_clean.jsonl','cb3538220aa94bd41d6dd33f02ee7ec9cbf62cb38d442dc48f68609606ec4ee5',2620),'libri_test_other':('manifest_librispeech_test_other.jsonl','28a7db0d1a751d3d2355648642c80b3260a7e8457518815758679330f3bdf799',2939)}
METHODS=('lora','adapter','prompt','sft')
data={};vectors={key:{} for key in M};scores={};audit={}
for name,(file,digest,n) in M.items():
 manifest=ROOT/'data'/file
 assert sha(manifest)==digest
 truth=rows(manifest);assert len(truth)==n==len({x['id'] for x in truth})
 refs=[norm(x['text']) for x in truth]
 words=np.array([len(s.split()) for s in refs],dtype=np.int64)
 speakers=sorted({str(r['speaker_id']) for r in truth});index={s:i for i,s in enumerate(speakers)}
 inverse=np.array([index[str(r['speaker_id'])] for r in truth],dtype=np.int64)
 draws=np.random.default_rng(18781).integers(len(speakers),size=(5000,len(speakers)))
 weights=np.stack([np.bincount(d,minlength=len(speakers)) for d in draws])
 cw=np.bincount(inverse,weights=words,minlength=len(speakers)).astype(np.int64)
 data[name]=(truth,refs,words,speakers,inverse,weights,weights@cw)
 audit[name]=dict(recordings=n,reference_words=int(words.sum()),speakers=len(speakers),canonical_manifest_sha256=digest)
print('Frozen source cohorts',audit,flush=True)
assert {r['speaker_id'] for r in data['libri_test_clean'][0]}.isdisjoint(r['speaker_id'] for r in data['libri_test_other'][0])
def check(name,folder):
 truth,refs,words,speakers,inverse,weights,den=data[name]
 proto=read(folder/'run_config.json')['protocol']
 assert proto['manifests'][name]['sha256']==M[name][1]
 assert [proto[k] for k in ('device','dtype','num_beams','max_new_tokens','batch_size','max_samples','normalizer')]==['cuda','float16',1,424,32,None,'english']
 pred=folder/(name+'.predictions.jsonl');observed=rows(pred)
 assert len(observed)==len(truth)
 totals=Counter();err=np.zeros(len(truth),dtype=np.int64); caps=[]
 for i,(x,y) in enumerate(zip(truth,observed)):
  assert (x['id'],x['audio'],x['text'],str(x['speaker_id']))==(y['id'],y['audio'],y['reference'],str(y['speaker_id']))
  hyp=norm(y['hypothesis']);assert (refs[i],hyp)==(y['reference_normalized'],y['hypothesis_normalized']),(x['id'],refs[i],y['reference_normalized'],hyp,y['hypothesis_normalized'])
  a,b=refs[i].split(),hyp.split();e=Levenshtein.distance(a,b)
  h,s,d,ins=(y[k] for k in ('hits','substitutions','deletions','insertions'))
  assert min(h,s,d,ins)>=0 and s+d+ins==e and h+s+d==len(a) and h+s+ins==len(b),(name,x['id'])
  totals.update(dict(hits=h,substitutions=s,deletions=d,insertions=ins));err[i]=e
  if y['generation_limit_reached']:caps.append(y['id'])
 metrics=read(folder/(name+'.metrics.json'))
 assert all(metrics[k]==v for k,v in totals.items())
 assert metrics['reference_words']==int(words.sum()) and metrics['utterances']==len(truth)
 wer=100*int(err.sum())/int(words.sum());assert abs(wer-metrics['wer_percent'])<1e-10
 summary=read(folder/'summary.json');assert summary['status']=='complete' and abs(wer-summary['datasets'][name]['wer_percent'])<1e-10
 return err,dict(errors=int(err.sum()),wer=wer,counts=dict(totals),generation_cap_ids=caps,predictions_sha256=sha(pred),path=str(folder))
def contrast(name,diff):
 _,_,words,speakers,inverse,samples,den=data[name]
 ce=np.bincount(inverse,weights=diff,minlength=len(speakers)).astype(np.int64)
 out=100*(samples@ce)/den
 return dict(errors=int(diff.sum()),pp=100*int(diff.sum())/int(words.sum()),ci95=np.quantile(out,[.025,.975]).tolist())
conditions=['base',*[reg+'_'+m for reg in ('pooled','sequential') for m in METHODS]]
while len(scores)<len(conditions):
 registry=read(OUT/'evaluation_paths.json')
 for label in conditions:
  if label in scores:continue
  if label=='base': rel=registry['base'].get('test')
  else:
   regime,method=label.split('_')
   rel=(registry[regime][method] if regime=='pooled' else registry[regime][method]['3']).get('test')
  if not rel:continue
  folder=ROOT/rel
  if not (folder/'summary.json').is_file() or read(folder/'summary.json').get('status')!='complete':continue
  scores[label]={}
  for name in M:
   err,record=check(name,folder);vectors[name][label]=err;scores[label][name]=record
   record['minus_base']=contrast(name,err-vectors[name]['base'])
  scores[label]['eligible_both_raw_deltas_at_most_0.25pp']=all(scores[label][name]['minus_base']['pp']<=.25+1e-12 for name in M)
  print('AUDITED',label,[(n,scores[label][n]['errors'],round(scores[label][n]['minus_base']['pp'],3)) for n in M],flush=True)
 if len(scores)<len(conditions):time.sleep(15)
shifts={m:{n:contrast(n,vectors[n]['sequential_'+m]-vectors[n]['pooled_'+m]) for n in M} for m in METHODS}
report=dict(scores=scores,source_manifests=audit,sequential_minus_pooled=shifts,draws=5000,seed=18781,
            inference='Each clean/other WER and delta uses corpus word weighting. Each confidence interval resamples its own observed speakers. Eligibility requires each point delta <=0.25 pp.')
TMP.write_text(json.dumps(report,indent=2),encoding='utf8')
print('ALL NINE FORMAL SOURCE CONDITIONS VERIFIED',TMP,flush=True)

