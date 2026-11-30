from pathlib import Path
import sys,time,psutil
from filelock import FileLock
R=Path.cwd()/'whisper-native-runtime';sys.path.insert(0,str(R))
import native_offloaded_reporting_probe as w
import native_bounded_reporting as b
labels=('base','prompt','sft','adapter','lora')
while True:
    remaining=[m for m in labels if not (w.QUAL/('verified-'+m+'.json')).is_file()]
    if not remaining:print('All five v2 class receipts exist',flush=True);break
    reg=b.read(b.STUDY/'evaluation_paths.json')
    if all('test' in reg['pooled'][m] and 'test' in reg['sequential'][m]['3'] for m in ('lora','adapter','sft','prompt')):
        print('All formal endpoints already verified by the standard reporter',flush=True);break
    made=False
    with FileLock(str(R/'gpu.lock')):
        free=b.free_mib()
        if 2150<=free<3116 and psutil.virtual_memory().available>=6000*2**20:
            cap=min(w.MAX_CAP,free-b.MARGIN)
            print('Using low-capacity release for',remaining[0],free,'MiB',flush=True)
            c=w.proof(remaining[0],32,cap,free);made=True
            if c:time.sleep(1)
    time.sleep(3 if made else 25)
