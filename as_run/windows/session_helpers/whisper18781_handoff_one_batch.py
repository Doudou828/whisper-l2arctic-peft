import sys,time,subprocess,psutil
from pathlib import Path
from filelock import FileLock
R=Path.cwd()/'whisper-native-runtime';sys.path.insert(0,str(R))
import native_bounded_reporting as b
import native_seqbn_headroom_retry as retry
retry.gate()
with FileLock(str(R/'gpu.lock')):
    progress=len(b.records(retry.OUTPUT/(retry.COHORT+'.predictions.jsonl')))
    if progress!=retry.START:
        print('Current controller cleared the previously failed batch',progress,flush=True);raise SystemExit(0)
    proc=psutil.Process(104376)
    args,cwd,env=proc.cmdline(),proc.cwd(),proc.environ()
    assert proc.ppid()==90200 and args[2].endswith('redecode_sequential_method_ranking.py') and '--primary-ready' in args
    assert not proc.children(recursive=True),'Scientific evaluator still active'
    proc.suspend()
    try:assert not proc.children(recursive=True)
    except BaseException:proc.resume();raise
    proc.terminate();proc.wait(10)
    if psutil.pid_exists(90200):psutil.wait_procs([psutil.Process(90200)],timeout=5)
    args[2]=str(R/'native_seqbn_headroom_controller.py')
    with (R/'eval-controller.log').open('ab') as stream:
        new=subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    print('Preserved controller args, env and cwd; installed one-batch retry hold and ordinary priority:',new.pid,flush=True)
