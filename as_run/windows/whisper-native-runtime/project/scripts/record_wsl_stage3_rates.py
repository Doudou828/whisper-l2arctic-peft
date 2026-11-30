"""Record independent wall-clock and update counts for the live third stage."""
from datetime import datetime,timezone
from pathlib import Path
import json,subprocess,time
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"runs/sequential_sft_prompt_18781"
C=OUT/"wsl_stage3_exclusive"
def now():return datetime.now(timezone.utc).isoformat()
def current(path):
    with path.open("rb") as f:f.seek(max(0,path.stat().st_size-500));return json.loads(f.read().splitlines()[-1])
def main():
    a=ROOT/json.loads((C/"started.json").read_text())["attempt"]
    train=a/"training_log.jsonl";done=a.parent.parent/"deployment.json"
    stream=C/"rate_samples.jsonl"
    old=None
    while True:
        fact=current(train); t=time.time()
        try:gpu=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True,timeout=4).strip()
        except (subprocess.SubprocessError,OSError):gpu=None
        row={"utc":now(),"epoch":fact["epoch"],"step":fact["step"],"loss":fact["loss"],"gradient_norm":fact["gradient_norm"],"gpu_free_mib_utilization_percent":gpu}
        if old:
            d=fact["step"]-old[1];dt=t-old[0]
            row.update(delta_updates=d,delta_seconds=dt,seconds_per_update=dt/d if d else None)
        with stream.open("a") as f:f.write(json.dumps(row)+"\n")
        old=(t,fact["step"])
        if done.is_file():break
        time.sleep(120)
    dep=json.loads(done.read_text())
    all_rows=[json.loads(l) for l in stream.open()]
    result={"attempt":a.relative_to(ROOT).as_posix(),"samples":len(all_rows),"updates":dep["steps"],"training_seconds":dep["fit_seconds"],"mean_training_seconds_per_update":dep["fit_seconds"]/dep["steps"],"epochs":{}}
    for k in (1,2,3):
        selected=[r for r in all_rows if r["epoch"]==k]
        rates=[r["seconds_per_update"] for r in selected if r.get("seconds_per_update") is not None]
        result["epochs"][str(k)]={"first_observed_step":selected[0]["step"] if selected else None,"last_observed_step":selected[-1]["step"] if selected else None,"sampler_min_seconds_per_update":min(rates) if rates else None,"sampler_max_seconds_per_update":max(rates) if rates else None}
    (C/"rate_summary.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()

