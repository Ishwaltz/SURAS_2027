"""Same registered cases and trajectory engine; new uniform policies only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time,json
from extension_common import *
from control_env import trajectory,OceanStore

def run(seed,steps):
    p=plan()
    if seed not in p['seeds'] or steps not in p['evaluation_checkpoints']:raise ValueError('Unapproved evaluation')
    cases=read(BASE/'development-cases.json')
    if len(cases)!=1536 or len({c['id'] for c in cases})!=1536 or any(c['scope']!='development' for c in cases):raise ValueError('Development case scope')
    run=EXT/'runs/variance'/f'uniform-{seed}';policy=run/f'policy-{steps}.zip';commit=read(run/f'checkpoint-{steps}.json')
    training_config=read(run/'config.json');training_provenance=read(run/'provenance.json')
    if (training_config['arm'],training_config['seed'],training_config['budget'],training_config['stage'])!=('uniform',seed,1000000,'variance'):raise ValueError('Wrong training category/allocation')
    training_sig,_=identity(training_config,BASE/'training-data','train',[base.SNAP/'revision/reviewer-response/entry-bank.json'])
    if training_sig!=training_provenance['signature'] or commit['signature']!=training_sig:raise ValueError('Training provenance differs')
    if commit['steps']!=steps or commit['updates']!=steps-500 or commit['policy_sha256']!=sha(policy):raise ValueError('Checkpoint uncommitted or changed')
    cfg=dict(arm='uniform',seed=seed,stage='variance',steps=steps,scope='development',guidance_speed=2.4,lookahead_m=25.)
    sig,provenance=identity(cfg,BASE/'development-ocean','development',[BASE/'development-cases.json',BASE/'case-lock.json',policy,run/f'checkpoint-{steps}.json',run/'provenance.json',run/'config.json'])
    stem=EXT/'evaluation'/f'uniform-{seed}-{steps}';receipt=stem.with_suffix('.receipt.json');payload=stem.with_suffix('.jsonl')
    with run_lock(stem.with_suffix('.lock')):
        if receipt.exists():verify_evaluation_receipt(receipt,sig,payload);return
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1);m=SAC.load(policy,device='cpu')
        if m.num_timesteps!=steps or m.seed!=seed or m._n_updates!=steps-500:raise ValueError('Policy metadata differs')
        store=OceanStore(BASE/'development-ocean',splits=('development',));tick=time.perf_counter();rows=[]
        for case in cases:
            gen=trajectory(store,case);obs,_,done,info=next(gen);decisions=0;ret=0.
            while not done:
                obs,reward,done,info=gen.send(m.predict(obs,deterministic=True)[0]);decisions+=1;ret+=reward
            rows.append(dict(case=case['id'],location=case['location'],date=case['date'],route=case['route'],residual=case['residual'],arm='uniform',seed=seed,steps=steps,complete=info['complete'],termination=info['termination'],gates=info['gates'],decisions=decisions,return_sum=ret,elapsed_s=info['elapsed_s'],effort=info['effort'],tracking_rms_m=info['cross_track_rms_m'],legs=info['legs']))
        tmp=payload.with_suffix('.partial');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf8');tmp.replace(payload)
        save(receipt,dict(at=now(),signature=sig,identity=provenance,payload_sha256=sha(payload),episodes=len(rows),complete=sum(r['complete'] for r in rows),data_edges=sum(r['termination']=='data_edge' for r in rows),wall_s=time.perf_counter()-tick))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('seed',type=int);a.add_argument('steps',type=int);v=a.parse_args();run(v.seed,v.steps)
