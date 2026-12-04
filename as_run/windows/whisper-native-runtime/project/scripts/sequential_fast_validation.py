"""Confirm nearby validation decisions at original batch size and retain all audit transcripts."""
import gc
import math
from pathlib import Path
import torch
from transformers import WhisperForConditionalGeneration,WhisperProcessor
from scripts import fit_sequential_sft_prompt as fit
from scripts.sequential_validation_offload import offloaded_validation
from scripts.soft_prompt import load_soft_prompt


class FastValidation:
    def __init__(self,method,stage,attempt,native):
        self.method=method
        self.stage=stage
        self.attempt=attempt
        self.native=native
        self.write=fit.write_json
        self.receipt=None
        self.snapshots={}
        self.raw=fit.load_manifest(fit.DATA/f"stage{stage}_val.jsonl")
        self.steps=math.ceil(len(fit.load_manifest(fit.DATA/f"stage{stage}_train.jsonl"))/16)
        prev=fit.OUT/method/f"stage{stage-1}/deployment.json" if stage>1 else fit.OUT/"stage0.json"
        self.snapshots[0]=fit.read(prev)

    def limited(self,model,processor,rows,dest,epoch):
        evaluate=fit.evaluate_dataset
        def batched(name,rows,out,model,processor,normalizer,torch,args,dtype):
            args.batch_size=4
            return evaluate(name,rows,out,model,processor,normalizer,torch,args,dtype)
        fit.evaluate_dataset=batched
        try:
            score=self.native(model,processor,rows,dest,epoch)
        finally:
            fit.evaluate_dataset=evaluate
        if epoch:
            config={**fit.read(self.attempt/"config.json"),"global_step":self.steps*epoch,"best_epoch":epoch,"best_val_wer":score["wer_percent"]}
            pub=fit.publish_full_checkpoint if self.method=="sft" else fit.publish_checkpoint
            snap=pub(model,dest/"candidate",config)
            state={"kind":"full" if self.method=="sft" else "prompt","checkpoint":str(snap.relative_to(fit.ROOT))}
            state["deployed_weights_sha256"]=fit.sha256(fit.weight_file(state))
            self.snapshots[epoch]=state
        return score

    def intercept(self,path,item):
        if path.name=="deployment.json" and path.parent==self.attempt.parent.parent:
            self.receipt=item
        else:
            self.write(path,item)

    def confirm(self):
        receipt=self.receipt
        if receipt is None:raise RuntimeError("Missing provisional deployment")
        fit.write_json=self.write
        candidates=receipt["validation"]
        counts=[round(c["reference_words"]*c["wer_percent"]/100) for c in candidates]
        nearest=[i for i,c in enumerate(counts) if c<=min(counts)+2]
        check={"batch_size":4,"near_tie_threshold_edits":2,"batch4_errors":counts,"confirmed":[]}
        checks={}
        def exact(epoch):
            state=self.snapshots[epoch]
            model_path=fit.ROOT/state["checkpoint"] if state["kind"]=="full" else fit.BASE
            model=WhisperForConditionalGeneration.from_pretrained(model_path,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
            model.generation_config.forced_decoder_ids=None
            model.config.forced_decoder_ids=None
            if state["kind"]=="prompt":
                model=load_soft_prompt(model,fit.ROOT/state["checkpoint"])
            p=WhisperProcessor.from_pretrained(fit.BASE,local_files_only=True)
            p.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
            model.to("cuda")
            with offloaded_validation(model):
                result=self.native(model,p,self.raw,self.attempt/f"batch16_confirmation_epoch_{epoch}",epoch)
            checks[epoch]=result
            del model
            torch.cuda.empty_cache()
        if len(nearest)>1:
            gc.collect()
            torch.cuda.empty_cache()
            for epoch in nearest:exact(epoch)
            # If the two kernels yield different errors for a close candidate, resolve all four from batch 16.
            if any(candidates[k]["wer_percent"]!=v["wer_percent"] for k,v in checks.items()):
                for epoch in range(4):
                    if epoch not in checks:exact(epoch)
        native_best=min(range(4),key=lambda i:checks.get(i,candidates[i])["wer_percent"])
        for epoch,out in sorted(checks.items()):
            check["confirmed"].append({"epoch":epoch,"batch4":candidates[epoch],"batch16":out})
            receipt["validation_seconds"]+=out["validation_seconds"]
            candidates[epoch]=out
        if native_best!=receipt["best_epoch"]:
            state=self.snapshots[native_best]
            receipt.update({k:state[k] for k in ("kind","checkpoint","deployed_weights_sha256")})
            flag={"full":"--full-checkpoint","prompt":"--soft-prompt"}.get(state["kind"])
            receipt["eval_checkpoint_args"]=[flag,state["checkpoint"]] if flag else []
        receipt.update(best_epoch=native_best,best_step=self.steps*native_best,best_val_wer=candidates[native_best]["wer_percent"],validation_batch_protocol={"default":4,"batch16_confirmed":sorted(checks),"near_tie_threshold_edits":2,"stage1_full_parity":"runs/sequential_sft_prompt_18781/lowmem_probe/batch4_enable.json"})
        check["published_best_epoch"]=native_best
        self.write(self.attempt/"batch_size_confirmation.json",check)
        self.write(self.attempt/"fit_summary.json",receipt)
        self.write(self.attempt.parent.parent/"deployment.json",receipt)

