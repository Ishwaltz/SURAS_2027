"""Same registered cases and trajectory engine; new uniform policies only."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time,json
from width_common import *
from control_env import trajectory,OceanStore

def run(width,seed,steps):
    p=plan()
    if seed not in p['seeds'] or steps not in p['evaluation_checkpoints']:raise ValueError('Unapproved evaluation')
    cases=read(BASE/'development-cases.json')
    if len(cases)!=1536 or len({c['id'] for c in cases})!=1536 or any(c['scope']!='development' for c in cases):raise ValueError('Development case scope')
    run,policy,training_sig=checkpoint(width,seed,steps)
    arm=arm_name(width)
    cfg=dict(arm=arm,seed=seed,stage='variance',steps=steps,scope='development',guidance_speed=2.4,lookahead_m=25.)
    sig,provenance=identity(cfg,BASE/'development-ocean','development',[BASE/'development-cases.json',BASE/'case-lock.json',policy,run/f'checkpoint-{steps}.json',run/'provenance.json',run/'config.json'])
    stem=EXT/'evaluation'/f'{arm}-{seed}-{steps}';receipt=stem.with_suffix('.receipt.json');payload=stem.with_suffix('.jsonl')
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
            rows.append(dict(case=case['id'],location=case['location'],date=case['date'],route=case['route'],residual=case['residual'],arm=arm,seed=seed,steps=steps,complete=info['complete'],termination=info['termination'],gates=info['gates'],decisions=decisions,return_sum=ret,elapsed_s=info['elapsed_s'],effort=info['effort'],tracking_rms_m=info['cross_track_rms_m'],legs=info['legs']))
        tmp=payload.with_suffix('.partial');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf8');tmp.replace(payload)
        save(receipt,dict(at=now(),signature=sig,identity=provenance,payload_sha256=sha(payload),episodes=len(rows),complete=sum(r['complete'] for r in rows),data_edges=sum(r['termination']=='data_edge' for r in rows),wall_s=time.perf_counter()-tick))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('width',type=int,choices=[45,90,135]);a.add_argument('seed',type=int);a.add_argument('steps',type=int);v=a.parse_args();run(v.width,v.seed,v.steps)
