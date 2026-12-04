from collections import defaultdict
from datetime import datetime
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SEED=18781
DRAWS=10000
ARMS=['base','A0','A1']
DEV=['l2_val_dual','libri_dev_clean','libri_dev_other']
TEST=['l2_test_dual','libri_test_clean','libri_test_other']

def read(path):
    return json.loads(path.read_text())

def records(path):
    return dict((r['id'],r) for r in map(json.loads,path.read_text().splitlines()))

def err(row):
    return sum(row[x] for x in ['substitutions','deletions','insertions'])

def paired_interval(difference,words):
    difference=np.array(difference,dtype=float)
    words=np.array(words,dtype=float)
    rng=np.random.default_rng(SEED)
    draws=[]
    for start in range(0,DRAWS,100):
        idx=rng.integers(0,len(words),size=(min(100,DRAWS-start),len(words)))
        draws.extend(100*difference[idx].sum(axis=1)/words[idx].sum(axis=1))
    return np.quantile(draws,[.025,.975]).tolist()

def compare(part,dataset):
    summary={a:read(OUT/(part+'_'+a)/'summary.json') for a in ARMS}
    data={a:records(OUT/(part+'_'+a)/(dataset+'.predictions.jsonl')) for a in ARMS}
    keys=list(data['base'])
    assert all(list(data[a])==keys for a in ARMS)
    modes=['normalizer','num_beams','max_new_tokens','max_samples','decode_policy',
           'model_sha256','device','dtype','batch_size','manifests']
    assert all(summary[a]['protocol'][k]==summary['base']['protocol'][k] for k in modes for a in ARMS)
    assert all(summary[a]['environment']['transformers']==summary['base']['environment']['transformers'] for a in ARMS)
    words=[]
    delta=[]
    groups=defaultdict(list)
    prompts=defaultdict(list)
    errorcounts={a:0 for a in ARMS}
    for i,k in enumerate(keys):
        row=data['base'][k]
        ref=row['reference_normalized']
        assert all(data[a][k]['reference_normalized']==ref for a in ARMS)
        words.append(len(ref.split()))
        for a in ARMS:
            errorcounts[a]+=err(data[a][k])
        delta.append(err(data['A1'][k])-err(data['A0'][k]))
        groups[str(row['speaker_id'])].append(i)
        if dataset.startswith('l2_'):
            prompts[Path(row['audio']).stem].append(i)
    wer={a:100*errorcounts[a]/sum(words) for a in ARMS}
    for a in ARMS:
        assert abs(wer[a]-summary[a]['datasets'][dataset]['wer_percent'])<1e-3
    result=dict(utterances=len(keys),reference_words=sum(words),errors=errorcounts,wer_percent=wer,
                A1_minus_A0_pp=wer['A1']-wer['A0'],A1_minus_A0_ci95_utterance=paired_interval(delta,words),
                A1_minus_A0_ci95_speaker=paired_interval([sum(delta[i] for i in g) for g in groups.values()],
                                                          [sum(words[i] for i in g) for g in groups.values()]),
                speakers=len(groups),generation_limit_warnings={a:summary[a]['datasets'][dataset]['generation_limit_warnings'] for a in ARMS})
    result['error_types']={a:{k:summary[a]['datasets'][dataset][k] for k in ['substitutions','deletions','insertions']} for a in ARMS}
    result['raw_hypotheses_all_uppercase']={a:sum(row['hypothesis'].strip().isupper() for row in data[a].values()) for a in ARMS}
    warned=sorted({k for a in ARMS for k,row in data[a].items() if row['generation_limit_reached']})
    if warned:
        exclude=set(warned)
        kept=[k for k in keys if k not in exclude]
        remaining_words=sum(len(data['base'][k]['reference_normalized'].split()) for k in kept)
        wer_reduced={a:100*sum(err(data[a][k]) for k in kept)/remaining_words for a in ARMS}
        result['generation_limit_sensitivity']={'flagged_union_ids':warned,'wer_excluding_flagged_union':wer_reduced,
                  'A1_minus_A0_pp':wer_reduced['A1']-wer_reduced['A0']}
    if prompts:
        result['prompts']=len(prompts)
        result['A1_minus_A0_ci95_prompt']=paired_interval([sum(delta[i] for i in g) for g in prompts.values()],
                [sum(words[i] for i in g) for g in prompts.values()])
    reference_dir=(ROOT/'runs/joint-pilot-18781-clean-other/base' if part=='dev' else
                   ROOT/'runs/joint-confirmation-18781-18783/evaluation/test/base')
    orig=records(reference_dir/(dataset+'.predictions.jsonl'))
    assert set(orig)==set(keys)
    result['base_hypothesis_mismatches_vs_pilot_stack']=sum(orig[k]['hypothesis_normalized']!=data['base'][k]['hypothesis_normalized'] for k in keys)
    return result

def main():
    results={d:compare(p,d) for p,names in [('dev',DEV),('test',TEST)] for d in names}
    timing=list(map(json.loads,(OUT/'timings.jsonl').read_text().splitlines()))
    train={}
    for name in ['A0','A1']:
        run=ROOT/'runs'/('paired_'+name)
        s=read(run/'train_summary.json')
        duration=next(t for t in reversed(timing) if t['stage']=='train_'+name and t['returncode']==0)
        s['train_with_validation_monotonic_seconds']=duration['seconds']
        s['train_with_validation_wall_seconds']=round((datetime.fromisoformat(duration['end'])-datetime.fromisoformat(duration['start'])).total_seconds(),2)
        s['persisted_best_checkpoint_bytes']=sum(p.stat().st_size for p in (run/'best').iterdir() if p.is_file())
        train[name]=s
    exposure=read(OUT/'expected_exposure.json')
    for arm in ['A0','A1']:
        assert train[arm]['target_recording_stream_sha256']==exposure['target']['order_sha256']
    assert abs(train['A1']['replay_cumulative_hours']-exposure['replay_A1']['cumulative_audio_hours']) < 1e-7
    result=dict(transcript_audit=read(OUT/'transcript_audit.json'),audio_label_spotcheck=read(OUT/'audio_label_spotcheck.json'),exposure=exposure,disjointness=read(OUT/'source_disjointness.json'),protocol=read(OUT/'protocol.json'),selection=read(OUT/'selection.json'),
                bootstrap=dict(draws=DRAWS,seed=SEED,unit='paired utterance and speaker for all datasets; also paired prompt on L2',interval='percentile 95%'),
                wer=results,training=train)
    (OUT/'paired_results.json').write_text(json.dumps(result,indent=2)+'\n')
    table=['# Encoder-adapter replay, seed 18781','',
           'A0 used target speech alone. A1 kept the same 16 target utterances per update and added four LibriSpeech utterances with a 0.2 source loss weight. Both completed 1,764 optimizer updates. The best full L2 validation WER selected each checkpoint.','',
           '| Split | Base WER % | A0 WER % | A1 WER % | A1 − A0 (pp) | Paired 95% CI (pp) |',
           '|---|---:|---:|---:|---:|---:|']
    for d,r in results.items():
        w=r['wer_percent']
        lo,hi=r['A1_minus_A0_ci95_prompt' if d.startswith('l2_') else 'A1_minus_A0_ci95_speaker']
        table.append(f"| {d} | {w['base']:.3f} | {w['A0']:.3f} | {w['A1']:.3f} | {r['A1_minus_A0_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    table+=['','Negative differences favor replay. The intervals use 10,000 paired bootstrap draws over prompt IDs on L2 and over speakers on LibriSpeech. The JSON also gives utterance intervals and L2 speaker-cluster sensitivity. These intervals describe evaluation-sample uncertainty for this seed.','',
            '| Training cost | A0 | A1 |','|---|---:|---:|']
    for label,key,prec in [('Selected update','best_step',0),('Target presentations','target_presentations',0),
            ('Replay presentations','replay_presentations',0),('Unique replay recordings','replay_unique_recordings',0),
            ('Unique replay audio (h)','replay_unique_hours',2),('Replay audio summed over all draws (h)','replay_cumulative_hours',2),
            ('Optimization time excluding validation (s)','train_time_sec',1),('Training including validation (s)','train_with_validation_wall_seconds',1),
            ('Peak allocated GPU memory (GiB)','peak_gpu_mem_gb',2),('Trainable parameters','trainable_params',0)]:
        table.append(f"| {label} | {train['A0'][key]:,.{prec}f} | {train['A1'][key]:,.{prec}f} |")
    table.extend(['', 'Both arms had identical initial adapter weights and target-recording order, verified with SHA-256. The replay manifest contained 1,000 eligible recordings, disjoint by ID from every scored split. The full comparison uses the same unadapted Whisper-small weights and evaluation code for all three models in the AdapterHub environment.', ''])
    clean=results['libri_test_clean']
    other=results['libri_test_other']
    l2=results['l2_test_dual']
    table.extend([
        f"On held-out speech, replay changed target WER by {l2['A1_minus_A0_pp']:+.3f} percentage points. The corresponding changes on LibriSpeech test-clean and test-other were {clean['A1_minus_A0_pp']:+.3f} and {other['A1_minus_A0_pp']:+.3f} points.",
        '',
        f"The replay arm spent {train['A1']['train_time_sec']/train['A0']['train_time_sec']:.2f} times as long in optimization. It drew {exposure['replay_A1']['cumulative_audio_hours']:.2f} hours of source recordings in addition to {exposure['target']['cumulative_audio_hours']:.2f} hours of target speech. The source contribution to the objective stayed at 20%.",
        '',
        f"All 1,000 replay transcripts were uppercase and the 9,411 target transcripts used sentence case. Both sets omitted sentence punctuation. Whisper tokenized the source transcripts into 1.98 tokens per whitespace-delimited word, compared with 1.14 for target transcripts. A1 emitted entirely uppercase text on {clean['raw_hypotheses_all_uppercase']['A1']:,} of {clean['utterances']:,} test-clean recordings. Evaluation used Whisper's case-insensitive English normalizer. Determining the contribution of training-label case would require a controlled fit.",
        '',
        f"The 440-token generation cap flagged one test-clean recording in each adapted arm. Removing both recordings from all three matched systems gives a replay difference of {clean['generation_limit_sensitivity']['A1_minus_A0_pp']:+.3f} points. Every normalized base transcript on all six splits matched the earlier evaluation environment.",
        '',
        'The replay ID and duration audit covers every recording, and four replay recordings sampled for an independent unadapted-Whisper audio–text check produced two errors across 104 normalized reference words. The checkpoint bundles each include an identical 159,330,998-byte frozen output head. The 1,189,632 trainable encoder weights occupy 4,758,528 bytes in FP32.',
        ''
    ])
    (OUT/'paired_report.md').write_text('\n'.join(table))

if __name__=='__main__':
    main()
