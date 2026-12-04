import json,math,sys,time,subprocess,psutil
from pathlib import Path
from filelock import FileLock
R=Path.cwd()/'whisper-native-runtime'
sys.path.insert(0,str(R))
import native_offloaded_reporting_probe as w
import native_bounded_reporting as b
names=['verified-'+n+'.json' for n in ('base','lora','adapter','prompt','sft')]+['verified-source-long-'+n+'.json' for n in ('base','prompt','sft')]
total_rows=0; peaks=[]
for n in names:
 p=w.QUAL/n
 if not p.exists():raise SystemExit("Waiting for "+n)
 rec=b.read(p)
 assert rec['returncode']==0 and rec['minimum_sampled_driver_free_mib']>=b.MARGIN,n
 if n.startswith('verified-source-long-'):
  assert rec['rows']==68 and len(rec['qualified_source_subsets'])==2
  if rec['model'] in ('sft','prompt'):assert rec['reference_host']=='native Windows'
  else:assert 'common_base_test' in next(iter(rec['qualified_source_subsets'].values()))['native_or_archived_match_reference']
  cohorts=rec['qualified_source_subsets']
  total_rows+=rec['rows']
 else:
  assert rec['evaluator_sha256']==b.sha(b.EVAL) and rec['cache_helper_sha256']==b.sha(R/'seqbn_generation_cache.py')
  cohorts=rec['cohorts']
  total_rows+=rec['recordings']
 peaks.extend(v['peak_allocated_mib'] for v in cohorts.values())
assert total_rows==556 and len(peaks)==17+0
marker={'variant':'Cross-attention cache stored on host between decoder layers, dormant FP16 decoder weights parked during encoder execution, original CUDA arithmetic and batch boundaries','receipts':{n:b.sha(w.QUAL/n) for n in names},'records_checked_with_overlapping_cohorts':total_rows,'maximum_observed_peak_mib':max(peaks),'frozen_evaluator_sha256':b.sha(b.EVAL),'transport_sha256':b.sha(R/'seqbn_generation_cache.py'),'worker_sha256':b.sha(R/'native_offloaded_reporting_probe.py'),'supervisor_sha256':b.sha(R/'native_bounded_reporting.py'),'ordinary_priority_threshold_mib':b.ORDINARY,'headroom_mib':b.MARGIN}
ready=R/'reporting_capacity/enable-qualified-cross-cache.json'
with FileLock(str(R/'gpu.lock')):
 proc=psutil.Process(52000)
 cmd,env,wd=proc.cmdline(),proc.environ(),proc.cwd()
 assert proc.ppid()==88148 and cmd[2].endswith('redecode_sequential_method_ranking.py') and '--primary-ready' in cmd
 if proc.children(recursive=True):raise RuntimeError('Formal evaluation is active; perform the handoff after it releases the GPU lock')
 paths=b.read(b.STUDY/'evaluation_paths.json')
 if all('test' in paths['pooled'][m] and 'test' in paths['sequential'][m]['3'] for m in ('lora','adapter','sft','prompt')):
  print('All eight formal endpoints already verified; ordinary report continues without restart',flush=True);raise SystemExit(0)
 for p in (b.EVAL,R/'native_offloaded_reporting_probe.py',R/'native_bounded_reporting.py'):
  compile(p.read_bytes(),str(p),'exec')
 proc.suspend()
 try:
  assert not proc.children(recursive=True)
  b.save(ready,marker)
 except BaseException:
  proc.resume();raise
 proc.terminate(); proc.wait(timeout=10)
 wrapper=psutil.Process(88148) if psutil.pid_exists(88148) else None
 if wrapper:psutil.wait_procs([wrapper],timeout=5)
 stream=(R/'eval-controller.log').open('ab')
 with stream:
  new=subprocess.Popen(cmd,cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
 print('Sealed',len(names),'receipts,',total_rows,'record checks. Restored native formal controller',new.pid,'maximum live control peak',max(peaks),flush=True)
