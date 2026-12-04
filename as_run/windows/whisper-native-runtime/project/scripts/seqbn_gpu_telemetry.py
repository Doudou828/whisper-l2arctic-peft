"""Obtain current NVIDIA free memory with a bounded child-process lifetime."""
import subprocess

SMI = "/usr/lib/wsl/lib/nvidia-smi"
pending = []


def free_mib(timeout=3.0, command=None):
    global pending
    pending = [p for p in pending if p.poll() is None]
    if pending:
        return None
    argv = command or [SMI,"--query-gpu=memory.free","--format=csv,noheader,nounits"]
    p = subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         start_new_session=True,close_fds=True,text=True)
    try:
        output,_=p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            p.kill()
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=.2)
        except subprocess.TimeoutExpired:
            pending.append(p)
        if p.stdout:
            p.stdout.close()
        return None
    if p.returncode or not output.strip():
        return None
    try:
        return int(output.strip().splitlines()[0])
    except (ValueError,IndexError):
        return None

