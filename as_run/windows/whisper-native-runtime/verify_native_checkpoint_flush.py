from pathlib import Path
import sys,os,tempfile,json,hashlib
import torch
from transformers import WhisperForConditionalGeneration,WhisperConfig
R=Path(__file__).resolve().parent; ROOT=R/"project";sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts import training_checkpoint as cp
from scripts.soft_prompt import attach_soft_prompt,prompt_parameter,load_soft_prompt
from native_checkpoint_windows import install
install()
def sha(path):
 with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def tiny():
 return WhisperForConditionalGeneration(WhisperConfig(vocab_size=32,d_model=16,encoder_layers=1,decoder_layers=1,encoder_attention_heads=2,decoder_attention_heads=2,encoder_ffn_dim=32,decoder_ffn_dim=32,max_source_positions=30,max_target_positions=50,bos_token_id=1,pad_token_id=0,eos_token_id=2,decoder_start_token_id=1))
result={}
with tempfile.TemporaryDirectory(prefix="checkpoint-win-test-",dir=R) as folder:
 dest=Path(folder)
 model=WhisperForConditionalGeneration.from_pretrained(ROOT/"models/whisper-small",local_files_only=True)
 attach_soft_prompt(model,20,18781)
 expected=prompt_parameter(model).detach().clone()
 for method,mod,pub in [("prompt",model,cp.publish_checkpoint),("sft",tiny(),cp.publish_full_checkpoint)]:
  ptr=dest/method/"best"
  snap=pub(mod,ptr,{"global_step":198,"best_val_wer":10.0})
  assert cp.resolve_checkpoint(ptr,training=False)==snap
  inventory=json.loads((snap/"checkpoint.json").read_text())
  assert all(sha(snap/k)==v for k,v in inventory.items())
  if method=="prompt":
   base=WhisperForConditionalGeneration.from_pretrained(ROOT/"models/whisper-small",local_files_only=True)
   assert torch.equal(prompt_parameter(load_soft_prompt(base,snap)),expected)
  else:
   rebuilt=WhisperForConditionalGeneration.from_pretrained(snap,local_files_only=True)
   assert all(torch.equal(v,rebuilt.state_dict()[k]) for k,v in mod.state_dict().items())
  result[method]={"file_hashes":inventory,"resolved_atomic_pointer":True,"reloaded_weights_bitwise_equal":True}
(R/"native_checkpoint_flush_verification.json").write_text(json.dumps(result,indent=2)+"\n")
print(result,flush=True)
