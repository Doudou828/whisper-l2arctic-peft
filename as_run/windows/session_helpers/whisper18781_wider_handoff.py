import sys,time,subprocess,psutil
from pathlib import Path
from filelock import FileLock
R=Path.cwd()/'whisper-native-runtime';sys.path.insert(0,str(R))
import native_wider_reporting_controller as wider
import native_bounded_reporting as b
expected=b.STUDY/'common_adapter_stage2_test'
assert any(wider.hit_cap(q,3100) for _,q in wider.read_attempts(expected.resolve()))
with FileLock(str(R/'gpu.lock')):
    registry=b.read(b.STUDY/'evaluation_paths.json')
    if all(len(v)==2 for group in registry['sequential'].values() for v in group.values()):
        print('Complete existing registry; no restart needed',flush=True);raise SystemExit(0)
    proc=psutil.Process(101920);args,cwd,env=proc.cmdline(),proc.cwd(),proc.environ()
    assert proc.ppid()==90928 and args[2].endswith('native_seqbn_headroom_controller.py') and '--primary-ready' in args
    assert not proc.children(recursive=True),'Active evaluation still owns its subprocess'
    proc.suspend()
    try:assert not proc.children(recursive=True)
    except BaseException:proc.resume();raise
    proc.terminate();proc.wait(10)
    if psutil.pid_exists(90928):psutil.wait_procs([psutil.Process(90928)],timeout=5)
    args[2]=str(R/'native_wider_reporting_controller.py')
    with (R/'eval-controller.log').open('ab') as stream:
        new=subprocess.Popen(args,cwd=cwd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
    print('Formal supervisor preserved prior state and launch environment; launcher PID',new.pid,flush=True)
