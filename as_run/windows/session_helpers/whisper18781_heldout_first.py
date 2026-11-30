from pathlib import Path
import psutil, tempfile, os, time, sys, subprocess
project=(Path.cwd()/'whisper-native-runtime').resolve()
ready=project/'project/runs/sequential-method-ranking-18781/primary_target_readout/primary_target_readout.json'
proc=psutil.Process(67136); cmd=proc.cmdline(); env=proc.environ(); wd=proc.cwd()
assert proc.ppid()==98480 and cmd[2].endswith('redecode_sequential_method_ranking.py') and '--primary-ready' in cmd
proc.suspend()
try:
    assert not ready.is_file() and not proc.children(recursive=True)
    print('Verified and suspended the idle formal controller while the target readout runs', flush=True)
    script=project/'project/scripts/redecode_sequential_method_ranking.py'
    for _ in range(120):
        if 'primary_tests_pending = all_fixed' in script.read_text():break
        time.sleep(1)
    else:raise RuntimeError('Reporter priority edit unavailable')
    compile(script.read_bytes(),str(script),'exec')
except BaseException:
    proc.resume()
    raise
proc.terminate(); proc.wait(timeout=10)
finished,alive=psutil.wait_procs([psutil.Process(98480)] if psutil.pid_exists(98480) else [],timeout=5)
log=project/'eval-controller.log'
try:stream=log.open('ab')
except PermissionError:stream=(project/'eval-controller-priority.log').open('ab')
with stream:
    new=subprocess.Popen(cmd,cwd=wd,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
print('Restored same commands, environment and cwd for formal controller',new.pid,stream.name,flush=True)
