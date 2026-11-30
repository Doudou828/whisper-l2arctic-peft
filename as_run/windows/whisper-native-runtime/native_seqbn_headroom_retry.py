"""Safely reattempt one known original physical batch without changing frozen numerical operations."""
from contextlib import contextmanager
import hashlib,json,math,os,sys,time
from pathlib import Path
import native_bounded_reporting as b
import native_offloaded_reporting_probe as original

HERE = b.HERE
EVIDENCE = HERE/"reporting_headroom_retry"
FAILED = b.HISTORY/"attempts/1795921136792417300-cross-kv-decode/attempt.json"
OUTPUT = b.STUDY/"common_adapter_stage3_test"
TARGET = 1880
MARGIN = 650
EXTRA = 256
START, END = 511, 543
COHORT = "libri_test_clean"
FIELDS = ("id","reference","hypothesis","reference_normalized","hypothesis_normalized","generation_limit_reached","hits","substitutions","deletions","insertions")

def worker(initial,receipt,args):
    import torch
    import seqbn_generation_cache as transfer
    old=transfer.offload_validation_cross_cache
    @contextmanager
    def observe(model,*a,**kw):
        state={"starting_cap_mib":initial,"target_cap_mib":TARGET,"permitted_cap_mib":initial,
               "driver_reserve_mib":MARGIN,"additional_reserve_mib":EXTRA,"max_decoder_calls":0,"admissions":[]}
        last_sample=0.;num_calls=0
        def check(decoder,inputs,kwargs):
            nonlocal last_sample,num_calls
            num_calls+=1
            state["max_decoder_calls"]=num_calls
            if num_calls<3 or time.monotonic()-last_sample<2:return
            last_sample=time.monotonic()
            try:
                f1=b.free_mib()
                time.sleep(.04)
                f2=b.free_mib()
            except (OSError,ValueError,IndexError,TimeoutError):return
            state["minimum_sampled_inside_batch_mib"]=min(state.get("minimum_sampled_inside_batch_mib",min(f1,f2)),f1,f2)
            if min(f1,f2)<MARGIN+96:
                b.save(receipt.parent/"live-admission.json",state)
                raise torch.cuda.OutOfMemoryError("Out of memory guard: guarded original batch yielded before loss of the physical reserve")
            if state["permitted_cap_mib"]<TARGET:
                reserved=int(torch.cuda.memory_reserved(0)//2**20)
                live=int(torch.cuda.memory_allocated(0)//2**20)
                remaining=max(0,TARGET-reserved)
                guaranteed=min(f1,f2)-remaining
                if guaranteed>=MARGIN+EXTRA:
                    torch.cuda.set_per_process_memory_fraction(TARGET*2**20/torch.cuda.get_device_properties(0).total_memory)
                    state["permitted_cap_mib"]=TARGET
                    state["admissions"].append(dict(driver_free_mib=[f1,f2],allocator_reserved_mib=reserved,live_mib=live,
                        maximum_additional_allocator_mib=remaining,projected_remaining_mib=guaranteed,decoder_call=num_calls))
            b.save(receipt.parent/"live-admission.json",state)
        hook=model.model.decoder.register_forward_pre_hook(check,with_kwargs=True)
        try:
            with old(model,*a,**kw) as traffic:yield traffic
            state["batch_decoded"]=True
            b.save(receipt.parent/"live-admission.json",state)
            # The frozen evaluator persists all 32 predictions before it enters the next transcribe call.
            (receipt.parent/"yield-to-ordinary").touch()
        finally:hook.remove()
    transfer.offload_validation_cross_cache=observe
    original.worker(initial,receipt,args)

def gate():
    sealed=b.read(b.HISTORY/"enable-qualified-cross-cache.json")
    for p,key in ((b.EVAL,"frozen_evaluator_sha256"),(Path(original.__file__),"worker_sha256"),(HERE/"native_bounded_reporting.py","supervisor_sha256"),(HERE/"seqbn_generation_cache.py","transport_sha256")):
        assert b.sha(p)==sealed[key],(p,key)
    failed=b.read(FAILED)
    assert Path(failed['output'])==OUTPUT and failed['mode']=='cross-kv-offload' and 'out of memory' in failed['error']['message'].lower()
    assert failed['final_completed_rows'][COHORT+'.predictions.jsonl']==START
    return failed

def args_and_gold():
    baseline=b.STUDY/'common_pooled_adapter_test'
    proto=b.read(baseline/'run_config.json')['protocol']
    goldfile=baseline/(COHORT+'.predictions.jsonl')
    allrows=b.records(goldfile)
    flags=[x['duration_seconds']>30 for x in allrows]
    assert b.complete_boundary(flags,START)==START and b.complete_boundary(flags,END)==END and not any(flags[START:END])
    gold=allrows[START:END]
    assert any(v['generation_limit_reached'] for v in gold)
    mf=b.PROJECT/'data'/proto['manifests'][COHORT]['file'];assert b.sha(mf)==proto['manifests'][COHORT]['sha256']
    items=b.records(mf)[START:END];assert [v['id'] for v in items]==[v['id'] for v in gold]
    out=original.QUAL/'single-hard-batch-controls'/str(time.time_ns());out.mkdir(parents=True)
    subset=out/'hard-original-32.jsonl';subset.write_text(''.join(json.dumps(v)+'\n' for v in items),encoding='utf8')
    b.save(out/'qualification_manifests.json',{COHORT:str(subset)})
    args=['--model',str(b.PROJECT/'models/whisper-small'),'--offline','--device','cuda','--dtype','float16','--batch-size','32','--max-new-tokens','424','--num-beams','1','--datasets',COHORT,'--max-samples','32','--output-dir',str(out),'--adapter',proto['adapter_path']]
    return args,gold,out,goldfile

def episode(args,initial,free,label,qualification,log=None):
    # The sealed supervisor retains the watchdog, retry/resume and physical-batch writer.
    code,attempt=b.attempt(args,initial,free,label,qualification=qualification,public_log=log,worker_file=__file__,mode_name="cross-kv-offload")
    candidates=[p for p in (b.HISTORY/'attempts').glob('*-'+label) if (p/'attempt.json').is_file()]
    task=max(candidates)
    measurement=b.read(task/'live-admission.json') if (task/'live-admission.json').is_file() else {}
    augmented={"original_attempt":str(task/'attempt.json'),"dynamic_cap":measurement,"worker_sha256":b.sha(Path(__file__)),"free_at_start_mib":free,"original_base_cap_mib":initial,"returncode":code}
    b.save(EVIDENCE/'attempts'/(task.name+'.json'),augmented)
    return code,measurement,augmented

def qualify():
    from filelock import FileLock
    import psutil
    gate()
    while True:
        if (EVIDENCE/'qualification.json').is_file():return 0
        if (OUTPUT/'summary.json').exists() and b.read(OUTPUT/'summary.json').get('status')=='complete':
            print('Normal formal path finished the affected endpoint.',flush=True);return 0
        with FileLock(str(HERE/'gpu.lock')):
            free=b.free_mib()
            if 2120<=free<3116 and psutil.virtual_memory().available>6000*2**20:
                initial=min(1573,free-MARGIN)
                args,gold,out,source=args_and_gold()
                code,metric,aug=episode(args,initial,free,'headroom-hard-batch-qualification',True)
                if code:
                    print('Hard-batch qualification deferred',free,initial,metric,flush=True)
                    b.save(EVIDENCE/'control-failure.json',dict(time=time.time(),free=free,admission=metric));return code
                actual=b.records(out/(COHORT+'.predictions.jsonl'));assert len(actual)==len(gold)==32
                for x,y in zip(gold,actual):
                    if any(x[k]!=y[k] for k in FIELDS):raise ValueError('Physical-32 reference mismatch at '+x['id'])
                assert metric['batch_decoded'] and metric['admissions'] and metric['permitted_cap_mib']==TARGET
                assert min(a['projected_remaining_mib'] for a in metric['admissions'])>=MARGIN+EXTRA
                assert b.read(Path(aug['original_attempt']))['minimum_sampled_driver_free_mib']>=MARGIN
                b.save(EVIDENCE/'qualification.json',dict(aug,rows=32,manifest_one_based_rows=[START+1,END],
                    reference_predictions_sha256=b.sha(source),frozen_evaluator_sha256=b.sha(b.EVAL),offload_worker_sha256=b.sha(Path(original.__file__)),
                    reference_cap_ids=[x['id'] for x in actual if x['generation_limit_reached']],exact_fields=list(FIELDS),
                    measured_peak_mib=b.read(out/(COHORT+'.metrics.json'))['cuda_peak_allocated_bytes_this_session']/2**20,result_folder=str(out)))
                print('Guarded 32-record, 424-token worst-case control passed',metric,flush=True);return 0
        time.sleep(20)

def route(args,ordinary,**kw):
    if kw.get('qualify_only') or args is None or b.fixed_args(args).resolve()!=OUTPUT.resolve():return ordinary(args,**kw)
    failed=gate();pred=OUTPUT/(COHORT+'.predictions.jsonl')
    if not pred.is_file():return ordinary(args,**kw)
    raw=pred.read_bytes().splitlines()
    if raw:
        try:json.loads(raw[-1])
        except (ValueError,UnicodeDecodeError):raw.pop()
    if not START<=len(raw)<END:return ordinary(args,**kw)
    free=b.free_mib()
    if free>=3116 or min(original.MAX_CAP,free-MARGIN)>=failed['cap_mib']+256:return ordinary(args,**kw)
    proof=EVIDENCE/'qualification.json'
    if not proof.is_file():return b.BUSY
    import psutil
    if free<2120 or psutil.virtual_memory().available<6000*2**20:return b.BUSY
    verified=b.read(proof)
    if verified['worker_sha256']!=b.sha(Path(__file__)):raise RuntimeError("Qualified one-batch retry worker changed")
    if b.read(Path(verified['original_attempt']))['minimum_sampled_driver_free_mib']<MARGIN:raise RuntimeError("Qualification lost its physical reserve")
    previous=EVIDENCE/'scientific-failure.json'
    if previous.is_file() and free<b.read(previous)['free_at_start_mib']+128:return b.BUSY
    base_cap=min(free-MARGIN,failed['cap_mib'])
    code,state,a=episode(args,base_cap,free,'headroom-hard-batch-scientific',False,kw.get('public_log'))
    completed=b.records(pred)
    if len(completed)>=END and state.get('batch_decoded'):
        b.save(EVIDENCE/'scientific-success.json',dict(a,rows_completed_at_exit=len(completed),
            original_one_based_rows=[START+1,END],completed_ids=[v['id'] for v in completed[START:END]]))
        # Release the shared lock. On the next scheduling pass the 32 completed rows
        # select the established route and restore its conservative allowance.
        return b.BUSY
    b.save(previous,a)
    return b.BUSY if code==b.BUSY else code

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='_worker':worker(int(sys.argv[2]),Path(sys.argv[3]),sys.argv[4:])
    else:raise SystemExit(qualify())
