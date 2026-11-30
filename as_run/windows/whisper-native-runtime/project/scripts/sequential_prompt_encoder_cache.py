"""Cache deterministic, frozen encoder outputs within a stage under the actual feature hash and microbatch size."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput
from scripts import fit_sequential_sft_prompt as fit
from scripts.soft_prompt import prompt_parameter


class PromptEncoderCache:
    def __init__(self,model,rows,directory,load_audio_ref):
        self.model=model
        self.encoder=model.model.encoder
        self.forward=self.encoder.forward
        self.audio=load_audio_ref
        self.input_rows={str((fit.ROOT/r["audio"]).resolve()):r for r in rows}
        self.sequence=[]
        self.directory=Path(directory)
        self.directory.mkdir(exist_ok=False)
        self.slots={k:i for i,k in enumerate(self.input_rows)}
        self.dense=np.memmap(self.directory/"embeddings.float32",dtype="<f4",mode="w+",shape=(len(rows),1500,768))
        self.keys={}
        self.hits=self.misses=self.checks=0
        self.enabled=True
        self.encoder.forward=self.call
        self.evidence=[]

    def load_audio(self,path):
        self.sequence.append(str(path.resolve()))
        return self.audio(path)

    def raw_digest(self,feature):
        return hashlib.sha256(feature.detach().to("cpu").contiguous().numpy().tobytes()).hexdigest()

    def compare(self,a,b,ids):
        if not torch.equal(a,b):return {"hidden":False,"logits":False,"gradient":False}
        text=[self.input_rows[i]["text"] for i in ids]
        targets=fit.prompt_teacher(self.model,self.processor.tokenizer,text,"cuda")
        def outputs(hidden):
            with torch.enable_grad():
                result=self.model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden),**targets,use_cache=False)
                grad,=torch.autograd.grad(result.loss,prompt_parameter(self.model))
                return result.logits.detach(),grad.detach()
        la,ga=outputs(a)
        lb,gb=outputs(b)
        return {"hidden":True,"logits":torch.equal(la,lb),"gradient":torch.equal(ga,gb)}

    def call(self,features,*args,**kwargs):
        if torch.is_inference_mode_enabled() or not self.sequence:
            return self.forward(features,*args,**kwargs)
        ids,self.sequence=self.sequence,[]
        if self.encoder.training or torch.is_grad_enabled() or any(p.requires_grad for p in self.encoder.parameters()):
            raise ValueError("Cache requires frozen eval-mode encoder without gradients")
        if len(ids)!=len(features) or kwargs!={"return_dict":True} or args:
            raise ValueError("Unexpected training encoder inputs")
        if not self.enabled:return self.forward(features,**kwargs)
        n=len(ids)
        hashes=[self.raw_digest(x) for x in features]
        if all(self.keys.get((key,n))==digest for key,digest in zip(ids,hashes)):
            if n==4:
                cpu=np.stack([self.dense[self.slots[key]] for key in ids])
            else:
                cpu=np.stack([np.load(self.directory/f"tail_{self.slots[key]}_{n}.npy",allow_pickle=False) for key in ids])
            h=torch.from_numpy(cpu).to(features.device)
            if self.checks<3 or self.hits%512<n:
                expected=self.forward(features,**kwargs).last_hidden_state
                result=self.compare(expected,h,ids)
                self.evidence.append({"keys":[self.input_rows[k]["id"] for k in ids],"microbatch":n,**result})
                if not all(result.values()):
                    if self.hits:
                        raise ValueError("Cached and native FP32 outputs diverged after a verified hit")
                    self.enabled=False
                    return BaseModelOutput(last_hidden_state=expected)
                self.checks+=1
                if self.checks<=3:
                    return BaseModelOutput(last_hidden_state=expected)
            self.hits+=n
            return BaseModelOutput(last_hidden_state=h)
        real=self.forward(features,**kwargs)
        values=real.last_hidden_state.detach().to("cpu").numpy()
        for key,digest,hidden in zip(ids,hashes,values):
            prev=self.keys.get((key,n))
            if prev is not None and prev!=digest:
                raise ValueError("The same row and microbatch size produced different feature bytes")
            if n==4:self.dense[self.slots[key]]=hidden
            else:np.save(self.directory/f"tail_{self.slots[key]}_{n}.npy",hidden,allow_pickle=False)
            self.keys[(key,n)]=digest
        self.misses+=n
        return real

    def close(self):
        self.encoder.forward=self.forward
        self.dense.flush()
        report={"enabled":self.enabled,"hits":self.hits,"misses":self.misses,"unique_keys":len(self.keys),"bitwise_parity":self.evidence}
        fit.write_json(self.directory/"audit.json",report)
        return report

