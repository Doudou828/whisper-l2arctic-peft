"""Keep the frozen formal controller, adding the guarded retry for one documented physical batch."""
import runpy,sys
from pathlib import Path
import native_bounded_reporting as bounded
import native_seqbn_headroom_retry as targeted
old=bounded.run_locked
def handle(args=None,**kw):return targeted.route(args,old,**kw)
bounded.run_locked=handle
script=bounded.PROJECT/'scripts/redecode_sequential_method_ranking.py'
sys.path.insert(0,str(script.parent));sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
