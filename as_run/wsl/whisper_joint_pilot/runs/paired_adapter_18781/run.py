import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / "runs"
DEV = ["l2_val_dual", "libri_dev_clean", "libri_dev_other"]
TEST = ["l2_test_dual", "libri_test_clean", "libri_test_other"]
ARMS = ["A0", "A1"]
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                  TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                  TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT))
from scripts.eval_whisper import DATASETS, sha256

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def store(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def read(path):
    return json.loads(path.read_text())

def run(key,argv):
    started=utc()
    monotonic=time.monotonic()
    print(started,key,flush=True)
    store(OUT/"status.json",dict(stage=key,started=started))
    with (OUT/(key+".log")).open("a") as log:
        print(started,repr(argv),file=log,flush=True)
        result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
    rec=dict(command=argv,start=started,end=utc(),seconds=round(time.monotonic()-monotonic,2),
             returncode=result.returncode)
    with (OUT/"timings.jsonl").open("a") as records:
        print(json.dumps(dict(stage=key,**rec)),file=records)
    if result.returncode:
        raise RuntimeError(f"{key} exit {result.returncode}; see {OUT}/{key}.log")

def manifests():
    files={"train":"manifest_train_dual.jsonl","replay":"manifest_librispeech_replay_1000.jsonl",
          **{key:DATASETS[key][1] for key in DEV+TEST}}
    rows={k:[json.loads(line) for line in (ROOT/'data'/v).read_text().splitlines()]
          for k,v in files.items()}
    assert len(rows['train'])==9411 and len(rows['replay'])==1000
    replay_ids={r['id'] for r in rows['replay']}
    assert len(replay_ids)==1000
    overlap={k:sorted(replay_ids.intersection(r["id"] for r in arr))
             for k,arr in rows.items() if k!='replay'}
    assert not any(overlap.values()),overlap
    return {k:dict(recordings=len(rows[k]),sha256=sha256(ROOT/'data'/v)) for k,v in files.items()},overlap

def ckpt(arm):
    return TRAIN / ("paired_"+arm)

def train(arm):
    dest=ckpt(arm)
    if (dest/"train_summary.json").is_file():
        assert read(dest/"train_summary.json")['steps_run']==1764
        return
    if dest.exists():
        suffix=datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        dest.rename(dest.with_name(dest.name+".interrupted-"+suffix))
    argv=[sys.executable,"-u",str(OUT/"train_adapter_audit.py"),"--out_dir",str(dest),
          "--model","models/whisper-small","--placement","encoder","--bottleneck_dim","64",
          "--lr","1e-4","--batch_size","16","--grad_accum","1","--max_steps","1764",
          "--patience","0","--eval_every","200","--seed","18781","--num_workers","4",
          "--eval_batch_size","32"]
    if arm=="A1":
        argv.extend(["--replay_set","ls_replay","--replay_batch_size","4","--replay_weight","0.2"])
    run("train_"+arm,argv)

def evaluate(part,datasets,name):
    dest=OUT/(part+"_"+name)
    if (dest/"summary.json").is_file() and read(dest/"summary.json")['status']=='complete':
        return
    argv=[sys.executable,"-u","scripts/eval_whisper.py","--offline","--model","models/whisper-small",
          "--device","cuda","--dtype","float16","--batch-size","32","--datasets",*datasets,
          "--output-dir",str(dest),"--run-name",f"Paired adapter {name} {part}"]
    if name in ARMS:
        argv.extend(["--adapter",str(ckpt(name)/"best"),"--baseline-summary",str(OUT/(part+"_base")/"summary.json")])
    if (dest/"run_config.json").exists():
        argv.append("--resume")
    run(part+"_"+name,argv)

def main():
    import adapters,transformers,torch
    files,overlap=manifests()
    store(OUT/"protocol.json",dict(seed=18781,adapters=adapters.__version__,
          transformers=transformers.__version__,torch=torch.__version__,manifests=files,replay_id_overlap=overlap,
          selection="lowest full L2 dual validation WER at 0, every 200 steps and 1764; first wins ties",
          audited_training_script_sha256=sha256(OUT/"train_adapter_audit.py"),
          evaluation_script_sha256=sha256(ROOT/'scripts/eval_whisper.py'),
          library_model_script_sha256=sha256(ROOT/'scripts/adapter_model.py')))
    print(utc(),"waiting for GPU",flush=True)
    store(OUT/"status.json",dict(stage="waiting for GPU",started=utc()))
    with open("/tmp/whisper_18781_gpu.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print(utc(),"GPU acquired",flush=True)
        for arm in ARMS:
            train(arm)
        arms={arm:read(ckpt(arm)/"train_summary.json") for arm in ARMS}
        for metric in ['initial_adapter_sha256','target_recording_stream_sha256','target_presentations','steps_run','trainable_params']:
            assert arms['A0'][metric]==arms['A1'][metric],metric
        assert arms['A1']['target_presentations']==28224 and arms['A1']['replay_presentations']==7056
        assert arms['A0']['replay_presentations']==0
        selected={}
        for arm in ARMS:
            folder=ckpt(arm)
            vals=[j for j in map(json.loads,(folder/"log.jsonl").read_text().splitlines()) if "val_wer" in j]
            best=min(vals,key=lambda row:row['val_wer'])
            assert best['step']==arms[arm]['best_step']
            selected[arm]=dict(step=best['step'],validation_wer=best['val_wer'],
                               checkpoint_hashes={p.name:sha256(p) for p in sorted((folder/'best').iterdir()) if p.is_file()})
        lockfile=OUT/"selection.json"
        if lockfile.exists():
            assert read(lockfile)['arms']==selected
        else:
            store(lockfile,dict(locked_at_utc=utc(),arms=selected))
        for part,datasets in [('dev',DEV),('test',TEST)]:
            for name in ['base',*ARMS]:
                evaluate(part,datasets,name)
    print(utc(),"GPU released",flush=True)
    subprocess.run([sys.executable,str(OUT/'summarize.py')],check=True)
    store(OUT/"status.json",dict(stage="complete",finished=utc()))

if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        store(OUT/"status.json",dict(stage="failed",error=str(exc),at=utc()))
        raise
