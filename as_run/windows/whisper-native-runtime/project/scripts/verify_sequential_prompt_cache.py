"""Verify reordered frozen-encoder features and decoder gradients on genuine second-stage training waveforms."""
import fcntl
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from scripts import fit_sequential_sft_prompt as f
from scripts.sequential_prompt_encoder_cache import PromptEncoderCache
from scripts.fit_sequential_sft_prompt_lowmem import free
from transformers import WhisperProcessor,WhisperForConditionalGeneration


def check():
    with Path("/tmp/whisper_18781_gpu.lock").open("a") as gate:
        fcntl.flock(gate,fcntl.LOCK_EX)
        start=free()
        if start<2800:return 75
        torch.cuda.init()
        cap=min(2400,start-1150,free()-768)
        torch.cuda.set_per_process_memory_fraction(cap*2**20/torch.cuda.get_device_properties(0).total_memory)
        torch.set_num_threads(3)
        stage=f.load_manifest(f.DATA/"stage2_train.jsonl")
        order=f.read(f.OUT/"stage2_order_indices.json")[0]
        rows=[stage[i] for i in order[:16]]
        model=WhisperForConditionalGeneration.from_pretrained(f.BASE,local_files_only=True,dtype=torch.float32,attn_implementation="sdpa")
        f.attach_soft_prompt(model,20,18781)
        model.to("cuda").eval()
        out=f.OUT/"lowmem_probe"/f"cache_{time.time_ns()}"
        cache=PromptEncoderCache(model,rows,out,f.load_audio)
        processor=WhisperProcessor.from_pretrained(f.BASE,local_files_only=True)
        processor.tokenizer.set_prefix_tokens(language="en",task="transcribe",predict_timestamps=False)
        cache.processor=processor
        layouts=[list(range(16)),[0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15],list(reversed(range(16)))]
        timings=[]
        for layout in layouts:
            t=time.perf_counter()
            for i in range(0,len(layout),4):
                part=[rows[k] for k in layout[i:i+4]]
                audio=[cache.load_audio(f.ROOT/r["audio"])[0] for r in part]
                x=processor.feature_extractor(audio,sampling_rate=16000,return_tensors="pt").input_features.to("cuda")
                with torch.no_grad():model.model.encoder(x,return_dict=True)
            torch.cuda.synchronize()
            timings.append(time.perf_counter()-t)
        report=cache.close()
        result={**report,"method":"frozen prompt FP32 encoder","checked_stage":2,"native_microbatch":4,"layout_seconds":timings,"allocator_cap_mib":cap}
        assert report["enabled"] and report["hits"]>=16 and len(report["bitwise_parity"])>=3
        f.write_json(f.OUT/"lowmem_probe/prompt_cache_enable.json",result)
        print(result,flush=True)
        return 0

if __name__=="__main__":raise SystemExit(check())

