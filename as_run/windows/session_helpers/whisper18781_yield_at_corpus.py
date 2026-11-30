from pathlib import Path
import json,time,sys
r=Path('whisper-native-runtime').resolve();sys.path.insert(0,str(r));import native_bounded_reporting as b
out=b.STUDY/'common_prompt_stage3_test'
a=max((b.HISTORY/'attempts').glob('*-cross-kv-decode'))
assert a.name!='1795921136792417300-cross-kv-decode'
while not (out/'libri_test_clean.metrics.json').is_file():
    if (a/'attempt.json').is_file():print('Prompt worker already released the lock.',flush=True);raise SystemExit(0)
    time.sleep(2)
if not (a/'attempt.json').is_file() and not (out/'libri_test_other.metrics.json').is_file():
    b.save(a/'boundary-yield.json',dict(why='Allow queued one-batch allocator diagnostic and guard handoff after completed clean corpus',
          completed_clean_utterances=b.read(out/'libri_test_clean.metrics.json')['utterances'],output=str(out),utc_unix=time.time(),
          resume='Worker finishes any current physical batch, writes all predictions, and yields before the next transcribe call.'))
    (a/'yield-to-ordinary').touch()
    print('Requested original batch-boundary yield after all test-clean rows.',flush=True)
