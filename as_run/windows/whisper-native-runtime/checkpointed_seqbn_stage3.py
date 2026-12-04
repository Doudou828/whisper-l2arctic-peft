"""Apply nonreentrant activation checkpointing to the frozen physical-16 native fit."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cap", type=int, required=True)
    args=ap.parse_args()
    root=Path(__file__).resolve().parent
    probe=root/"seqbn-stage3-checkpoint-control.log"
    evidence=[json.loads(s) for s in probe.read_text().splitlines() if s.startswith("{")]
    control=next(r for r in evidence if r.get("compared_tensors")==48)
    assert control["native4_loss"]==control["checkpoint4_loss"]
    assert control["native_vs_checkpoint"]["relative_l2"] <= max(control["native_repeat"]["relative_l2"],control["checkpoint_repeat"]["relative_l2"])
    assert any(r.get("microbatch")==16 and r.get("training_verified") for r in evidence)
    assert any(r.get("validation_verified") and r.get("batch")==32 and r.get("validation_rows")==336 for r in evidence)
    assert any(r.get("probe_returncode")==0 for r in evidence)
    sys.path[:0]=[str(root/"adapter-packages"),str(root/"project/scripts")]
    import adapter_model
    import train_sequential_encoder_adapter_windows as original
    original_loader=adapter_model.load_whisper_with_adapter
    def load(*p,**kwargs):
        processor,model,name=original_loader(*p,**kwargs)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        assert model.is_gradient_checkpointing
        return processor,model,name
    adapter_model.load_whisper_with_adapter=load
    info=dict(stage=3,physical_batch=16,effective_batch=16,validation_batches=[4,8,32],
              mode="nonreentrant activation checkpointing",precision="bf16 autocast with float32 master weights",
              effect="recompute intermediate activations during backward",allocator_cap_mib=args.cap,
              parity_metric="Relative L2 and maximum absolute gradient difference across all 48 trainable tensors; cosine in the raw probe log used float32 accumulation and is not used for the comparison.",
              worker_sha256=original.sha(Path(__file__)),underlying_worker_sha256=original.sha(Path(original.__file__)),
              preflight_evidence=evidence,preflight_sha256=hashlib.sha256(probe.read_bytes()).hexdigest())
    stage=original.OUT/"stage3";stage.mkdir(parents=True,exist_ok=True)
    original.write(stage/"activation_checkpointing.json",info)
    original.train(argparse.Namespace(stage=3,microbatch=16,comparison_batch=32,memory_cap_mib=args.cap))


if __name__=="__main__":
    main()
