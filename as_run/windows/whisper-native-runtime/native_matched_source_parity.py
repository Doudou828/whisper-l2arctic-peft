"""Compare exact source prefixes and native long singletons between ordinary and relocated caches."""
from pathlib import Path
import json,time,sys
from filelock import FileLock
import psutil
import native_bounded_reporting as b
import native_offloaded_reporting_probe as w

area=w.QUAL
sets=('libri_test_clean','libri_test_other')
order=('prompt','sft')
def subset():
    match=next((area/'source-long').glob('base-*/qualification_manifests.json'))
    manifests=b.read(match)
    return manifests,{key:[v['id'] for v in b.records(Path(manifests[key]))] for key in sets}
def complete(folder):
    if not (folder/'summary.json').is_file():return False
    return b.read(folder/'summary.json').get('status')=='complete' and all((folder/(k+'.predictions.jsonl')).is_file() for k in sets)
def source_folder(method,ordinary):
    if ordinary:
        formal=b.STUDY/('common_pooled_'+method+'_test')
        if complete(formal):return formal
        parent=area/'ordinary-source-controls'
    else:
        parent=area/'source-long'
    matches=[f for f in parent.glob(method+'-*') if complete(f)]
    return max(matches) if matches else None
def evaluate(method,ordinary,free,files):
    cap=3100 if ordinary else min(w.MAX_CAP,free-b.MARGIN)
    p=w.PROJECT;parent=area/('ordinary-source-controls' if ordinary else 'source-long')
    out=parent/(method+'-'+str(time.time_ns()));out.mkdir(parents=True)
    b.save(out/'qualification_manifests.json',files)
    if ordinary:(out/'ordinary-reference-only').touch()
    proto=b.read(b.STUDY/('primary_target_readout/pooled_'+method)/'run_config.json')['protocol']
    flag,key=('--soft-prompt','soft_prompt_path') if method=='prompt' else ('--full-checkpoint','full_checkpoint_path')
    args=['--model',str(p/'models/whisper-small'),'--offline','--device','cuda','--dtype','float16','--batch-size','32','--max-new-tokens','424','--num-beams','1','--datasets',*sets,'--max-samples','34','--output-dir',str(out),flag,proto[key]]
    b.HISTORY=area
    rc,record=b.attempt(args,cap,free,('ordinary-' if ordinary else 'offload-')+'matched-source-'+method,qualification=True,worker_file=w.__file__)
    return rc
def record(method,normal,moved,ids):
    proof={}
    for key in sets:
        refs={v['id']:v for v in b.records(normal/(key+'.predictions.jsonl'))}
        actual=b.records(moved/(key+'.predictions.jsonl'))
        assert len(actual)==34 and [v['id'] for v in actual]==ids[key]
        assert all(refs[i]['duration_seconds']>30 for i in ids[key][-2:])
        for row in actual:
            for field in w.KEYS:
                if row[field]!=refs[row['id']][field]:raise ValueError(f"{method}/{key}/{row['id']}/{field}: same-host cache-transport mismatch")
        reference_file=normal/(key+'.predictions.jsonl')
        proof[key]=dict(records=34,source_prefix_and_long_ids=ids[key],source_ref_sha256=b.sha(reference_file),word_errors=sum(v[k] for v in actual for k in ('substitutions','deletions','insertions')),ref_words=sum(len(v['reference_normalized'].split()) for v in actual),peak_allocated_mib=b.read(moved/(key+'.metrics.json'))['cuda_peak_allocated_bytes_this_session']/2**20)
    a=next(b.read(v) for v in (area/'attempts').glob('*/attempt.json') if Path(b.read(v)['output'])==moved)
    b.save(area/('verified-source-long-'+method+'.json'),dict(a,rows=68,model=method,reference=str(normal),reference_host='native Windows',qualified_source_subsets=proof,transport=b.read(moved/'offload_traffic.json')))
    print('VERIFIED SAME NATIVE SOURCE',method,normal,moved,flush=True)

files,ids=subset()
while any(not (area/('verified-source-long-'+m+'.json')).is_file() for m in order):
    made=False
    for m in order:
        if (area/('verified-source-long-'+m+'.json')).is_file():continue
        normal,moved=source_folder(m,True),source_folder(m,False)
        if normal and moved:
            record(m,normal,moved,ids);made=True;continue
        with FileLock(str(w.HERE/'gpu.lock')):
            free=b.free_mib()
            if psutil.virtual_memory().available<6000*2**20:continue
            # Reserve only two short original full batches and four long singletons per missing ordinary control.
            if not normal and free>=3750:
                evaluate(m,True,free,files);made=True
            elif not moved and 2200<=free<3116:
                evaluate(m,False,free,files);made=True
        if made:time.sleep(3)
    if not made:time.sleep(12)
