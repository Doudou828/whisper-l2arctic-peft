"""Recompute each sequential checkpoint decision, its order receipts and predecessor hashes."""
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/sequential_sft_prompt_18781"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def verify():
    stages=[]
    total_predictions=0
    expected=read(OUT/"expected_order_sha256.json")
    methods=("sft","prompt")
    for method in methods:
        incoming=read(OUT/"stage0.json")
        for stage in (1,2,3):
            path=OUT/method/f"stage{stage}"/"deployment.json"
            dep=read(path)
            assert dep["method"]==method and dep["stage"]==stage
            assert dep["incoming_weights_sha256"]==incoming["deployed_weights_sha256"]
            assert dep["incoming_kind"]==incoming["kind"] and dep["incoming_checkpoint"]==incoming["checkpoint"]
            if dep["kind"]=="base":
                assert dep["checkpoint"] is None
                w=ROOT/"models/whisper-small/model.safetensors"
            else:
                w=ROOT/dep["checkpoint"]/("model.safetensors" if dep["kind"]=="full" else "soft_prompt.safetensors")
            assert sha(w)==dep["deployed_weights_sha256"]
            if dep["best_epoch"]==0:
                assert dep["deployed_weights_sha256"]==dep["incoming_weights_sha256"]
            assert dep["order_hashes"]==expected[f"stage{stage}"]
            n=dep["train_recordings"]
            assert dep["steps"]==3*math.ceil(n/16) and dep["target_presentations"]==n*3
            raw=[json.loads(line) for line in (ROOT/f"data/followup_18781/stage{stage}_val.jsonl").read_text().splitlines()]
            canonical={r["id"]:r["text"] for r in raw}
            scores=[]
            for i,score in enumerate(dep["validation"]):
                assert i==score["epoch"]
                records=[json.loads(line) for line in (ROOT/score["predictions"]).read_text().splitlines()]
                assert len(records)==len(raw) and {r["id"]:r["reference"] for r in records}==canonical
                errors=sum(r["substitutions"]+r["deletions"]+r["insertions"] for r in records)
                words=sum(r["substitutions"]+r["deletions"]+r["hits"] for r in records)
                value=100*errors/words
                assert math.isclose(value,score["wer_percent"],abs_tol=1e-10)
                scores.append(value)
                total_predictions+=len(records)
            choice=min(range(4),key=scores.__getitem__)
            assert len(scores)==4 and choice==dep["best_epoch"] and dep["best_step"]==math.ceil(n/16)*choice
            assert math.isclose(scores[choice],dep["best_val_wer"],abs_tol=1e-10)
            assert dep["trainable_parameters"]==(241734912 if method=="sft" else 15360)
            stages.append({"method":method,"stage":stage,"epochs_0_to_3_wer":scores,"best_epoch":choice,
                           "best_step":dep["best_step"],"verified_weights_sha256":dep["deployed_weights_sha256"]})
            incoming=dep
    result={"status":"verified","stage_fits":len(stages),"candidate_validations":4*len(stages),
            "per_recording_predictions_checked":total_predictions,"matched_training_orders":3,"fits":stages}
    p=OUT/"fit_verification.json"
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(p)
    return result


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))

