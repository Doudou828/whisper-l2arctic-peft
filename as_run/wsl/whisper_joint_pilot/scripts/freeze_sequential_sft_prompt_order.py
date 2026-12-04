"""Freeze full sequential target orders and verify their prefixes against the original LoRA DataLoader."""
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs/sequential_sft_prompt_18781"
DATA=ROOT/"data/followup_18781"


def orders(size,seed,drop_last):
    loader=DataLoader(range(size),batch_size=16,shuffle=True,drop_last=drop_last,num_workers=4,
                      persistent_workers=True,generator=torch.Generator().manual_seed(seed))
    return [[int(i) for batch in loader for i in batch] for epoch in range(3)]


def digest(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def freeze(path, data):
    raw=(json.dumps(data,indent=2)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f"Order receipt already differs: {path}")
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(raw);tmp.replace(path)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    receipts={}
    for stage in (1,2,3):
        ids=[json.loads(s)["id"] for s in (DATA/f"stage{stage}_train.jsonl").read_text().splitlines()]
        seed=18781+stage-1
        full=orders(len(ids),seed,False)
        original=orders(len(ids),seed,True)
        per_epoch=[]
        for epoch,(all_rows,used) in enumerate(zip(full,original),1):
            if sorted(all_rows)!=list(range(len(ids))) or len(used)!=len(ids)//16*16 or used!=all_rows[:len(used)]:
                raise ValueError(f"Order mismatch for stage {stage}, epoch {epoch}")
            per_epoch.append({"epoch":epoch,"records":len(all_rows),"full":digest([ids[i] for i in all_rows]),
                              "drop_last_prefix":digest([ids[i] for i in used])})
        receipts[f"stage{stage}"]=per_epoch
        freeze(OUT/f"stage{stage}_order_indices.json",full)
    freeze(OUT/"expected_order_sha256.json",receipts)
    print("All nine complete permutations exactly reproduce the original LoRA loaders' retained prefixes.")


if __name__=="__main__":
    main()

