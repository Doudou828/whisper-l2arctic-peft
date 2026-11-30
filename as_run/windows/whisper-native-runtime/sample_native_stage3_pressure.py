"""Read-only stage telemetry, without touching the live Python process or creating a CUDA context."""
from pathlib import Path
import datetime,json,subprocess,sys,time
import psutil
R=Path(__file__).resolve().parent
A=R/"project/runs/sequential_sft_prompt_18781/sft/stage3/attempts/002"
def read_step():
    p=A/"training_log.jsonl"
    with p.open("rb") as f:
        f.seek(max(0,p.stat().st_size-400));x=json.loads(f.read().splitlines()[-1])
        return x["step"],p.stat().st_mtime
def sample():
    step,last=read_step()
    procs=[]
    for p in psutil.process_iter(["pid","name","cmdline"]):
        try:
            args=p.info["cmdline"] or []
            if p.info["name"].lower()=="python.exe" and any(Path(a).name=="fit_native_lowmem_stage.py" for a in args[1:]) and args[-2:]==["sft","3"]:
                mem=p.memory_info()._asdict();io=p.io_counters()._asdict()
                procs.append({"pid":p.pid,"cpu_seconds":sum(p.cpu_times()[:2]),"rss_mib":mem["rss"]/2**20,"private_mib":mem.get("private",0)/2**20,"page_faults":mem.get("num_page_faults",0),"read_bytes":io["read_bytes"],"write_bytes":io["write_bytes"],"threads":p.num_threads()})
        except psutil.Error:pass
    values=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu,utilization.memory,power.draw,pcie.link.gen.current,pcie.link.width.current","--format=csv,noheader,nounits"],text=True,timeout=5).strip()
    return {"time":time.time(),"update":step,"last_log_write":last,"host_available_mib":psutil.virtual_memory().available/2**20,"gpu_free_coreutil_memutil_watts_pciegen_width":values,"processes":procs}
if __name__=="__main__":
    begin=time.monotonic()
    p=R/"native_stage3_pressure_observations.jsonl"
    while not (A.parent.parent/"deployment.json").is_file():
        s=sample()
        with p.open("a",encoding="utf-8") as f:f.write(json.dumps(s)+"\n")
        time.sleep(30)

