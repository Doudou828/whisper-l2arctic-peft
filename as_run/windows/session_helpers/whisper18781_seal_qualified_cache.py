import os,sys,time,subprocess
from pathlib import Path
R=Path.cwd()/'whisper-native-runtime';sys.path.insert(0,str(R))
import native_offloaded_reporting_probe as w
import native_bounded_reporting as b
while not all((w.QUAL/n).is_file() for n in ['verified-'+x+'.json' for x in ('base','lora','adapter','prompt','sft')]+['verified-source-long-'+x+'.json' for x in ('base','prompt','sft')]):
    reg=b.read(b.STUDY/'evaluation_paths.json')
    if all('test' in reg['pooled'][m] and 'test' in reg['sequential'][m]['3'] for m in ('lora','adapter','sft','prompt')):
        print('The eight formal endpoints completed before the fallback was needed.',flush=True);raise SystemExit(0)
    time.sleep(4)
import tempfile
script=Path(tempfile.gettempdir())/'whisper18781_enable_cross_cache.py'
raise SystemExit(subprocess.run([sys.executable,'-u',str(script)]).returncode)
