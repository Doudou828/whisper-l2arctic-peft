"""Widen standard CUDA-cache capacity only for outputs with a documented 3,100 MiB allocator OOM."""
import json,time,sys,runpy
from pathlib import Path
import native_bounded_reporting as b
import native_offloaded_reporting_probe as transport
import native_seqbn_headroom_retry as target_retry

ROOT=b.HERE/'reporting_wide_standard'
RESERVE=900

def read_attempts(out):
    result=[]
    for f in (b.HISTORY/'attempts').glob('*/attempt.json'):
        record=b.read(f)
        if Path(record['output'])==out:
            result.append((f,record))
    return sorted(result)

def hit_cap(record,minimum):
    return (record.get('returncode',0)!=0 and (record.get('cap_mib') or 0)>=minimum and
            'out of memory' in str(record.get('error','')).lower())

def fingerprints():
    return {'evaluator':b.sha(b.EVAL),'standard_worker':b.sha(Path(b.__file__)),
            'qualification_manifest_worker':b.sha(Path(transport.__file__)),
            'one_batch_manifest_builder':b.sha(Path(target_retry.__file__)),
            'wider_supervisor':b.sha(Path(__file__))}

def qualify(cap,free):
    signature=fingerprints()
    for p in sorted(ROOT.glob('qualified-*.json')):
        q=b.read(p)
        if q['fingerprints']==signature and q['cap_mib']<=cap:
            return True
    args,gold,out,ref=target_retry.args_and_gold()
    (out/'ordinary-reference-only').touch()
    code,attempt=b.attempt(args,cap,free,'wide-standard-hard-control',qualification=True,worker_file=transport.__file__,mode_name='larger-standard-cap-qualification')
    if code:return False
    rows=b.records(out/(target_retry.COHORT+'.predictions.jsonl'))
    assert len(gold)==len(rows)==32
    for g,r in zip(gold,rows):
        if any(g[k]!=r[k] for k in target_retry.FIELDS):raise ValueError('Capped standard hard-control mismatch at '+r['id'])
    if attempt['minimum_sampled_driver_free_mib']<RESERVE:return False
    peak=b.read(out/(target_retry.COHORT+'.metrics.json'))['cuda_peak_allocated_bytes_this_session']/2**20
    b.save(ROOT/('qualified-'+str(cap)+'.json'),dict(attempt,fingerprints=signature,physical_margin_at_admission_mib=free-cap,
       frozen_pooled_seqbn_reference_sha256=b.sha(ref),original_one_based_rows=[512,543],matched_fields=target_retry.FIELDS,
       exact_recording_count=32,exact_generation_limit_ids=[r['id'] for r in rows if r['generation_limit_reached']],observed_live_peak_mib=peak))
    print('Verified 32 native 424-token stress-control transcripts, flags and word counts at standard-cache cap',cap,flush=True)
    return True

def consider(out,args,public_log,history,free):
    if free>=b.ORDINARY:
        return None
    failures=[(p,x) for p,x in history if x['mode']=='bounded' and hit_cap(x,3100)]
    if not failures:return None
    cap=3800 if free>=3800+RESERVE else (3650 if free>=3650+RESERVE else 0)
    if cap:
        old=[x for _,x in history if x['mode']=='larger-standard-cap' and hit_cap(x,cap)]
        if old:return b.BUSY
        if not qualify(cap,free):return b.BUSY
        free=b.free_mib()
        if free>=b.ORDINARY:return None
        if free<cap+RESERVE:return b.BUSY
        code,details=b.attempt(args,cap,free,'wide-standard-scientific',public_log=public_log,mode_name='larger-standard-cap')
        return code
    # Reattempt with a different already-qualified cache placement, or admit the
    # standard route as soon as its ordinary/unrestricted headroom returns.
    # Avoid repeating an identical moderate-headroom relocation that already
    # yielded at the very same boundary before writing any new prediction.
    repeated=[x for _,x in history if x['mode']=='cross-kv-offload' and
              x.get('initial_completed_rows')==x.get('final_completed_rows') and
              'reporting capacity recovered' in str(x.get('error','')).lower() and
              abs(free-x['free_start_mib'])<256]
    if repeated:return b.BUSY
    enabled=b.HISTORY/'enable-qualified-cross-cache.json'
    if not enabled.is_file():return b.BUSY
    return transport.run_scientific_locked(args,free,public_log,b.read(enabled))

def controller():
    old=b.run_locked
    def handle(args=None,**kw):
        if args is None or kw.get('qualify_only'):return old(args,**kw)
        out=b.fixed_args(args).resolve()
        free=b.free_mib()
        result=consider(out,args,kw.get('public_log'),read_attempts(out),free)
        if result is not None:return result
        return target_retry.route(args,old,**kw)
    b.run_locked=handle
    script=b.PROJECT/'scripts/redecode_sequential_method_ranking.py'
    sys.path.insert(0,str(script.parent));sys.argv[0]=str(script)
    runpy.run_path(str(script),run_name='__main__')
if __name__=='__main__':controller()
