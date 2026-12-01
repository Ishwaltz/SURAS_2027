"""Fresh development evaluation with transitive identity and checked receipt reuse."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from common import *
import numpy as np
from control_env import trajectory,OceanStore,guidance,los_action

def run(arm,seed,stage,steps):
    if stage not in ('budget','variance') or arm not in (*ARMS,'endpoint','los'):raise ValueError('Development jobs only')
    cases=read(HERE/'development-cases.json');lock=read(HERE/'case-lock.json')
    if sha(HERE/'development-cases.json')!=lock['case_sha256'] or any(c['scope']!='development' for c in cases):raise ValueError('Case scope or identity differs')
    policy=HERE/'runs'/stage/f'{arm}-{seed}'/f'policy-{steps}.zip'
    cfg=dict(arm=arm,seed=seed,stage=stage,steps=steps,scope='development',guidance_speed=2.4,lookahead_m=25.)
    extra=[HERE/'development-cases.json',HERE/'case-lock.json']+([policy] if arm in ARMS else [])
    signature,provenance=identity(cfg,HERE/'development-ocean','development',extra)
    out=HERE/'evaluation'/stage/f'{arm}-{seed}-{steps}';rec=out.with_suffix('.receipt.json');rowsfile=out.with_suffix('.jsonl')
    with run_lock(out.with_suffix('.lock')):
        if rec.exists():
            verify_evaluation_receipt(rec,signature,rowsfile)
            return
        model=None
        if arm in ARMS:
            import torch
            from stable_baselines3 import SAC
            torch.set_num_threads(1);model=SAC.load(policy,device='cpu')
            if model.num_timesteps!=steps or model.seed!=seed:raise ValueError('Wrong model identity')
        store=OceanStore(HERE/'development-ocean',splits=('development',));tick=time.perf_counter();rows=[]
        for case in cases:
            gen=trajectory(store,case);obs,_,done,info=next(gen);decisions=0;ret=0.
            while not done:
                if arm=='endpoint':action=guidance(obs,2.4)
                elif arm=='los':
                    k=info['leg_index'];action=los_action(obs,case['points'][k-1],case['points'][k],(info['east_m'],info['north_m']),2.4,25.)
                else:action=model.predict(obs,deterministic=True)[0]
                obs,reward,done,info=gen.send(action);decisions+=1;ret+=reward
            rows.append(dict(case=case['id'],location=case['location'],date=case['date'],route=case['route'],residual=case['residual'],arm=arm,seed=seed,steps=steps,
                complete=info['complete'],termination=info['termination'],gates=info['gates'],decisions=decisions,return_sum=ret,
                elapsed_s=info['elapsed_s'],effort=info['effort'],tracking_rms_m=info['cross_track_rms_m'],legs=info['legs']))
        tmp=rowsfile.with_suffix('.partial');tmp.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows),encoding='utf8');tmp.replace(rowsfile)
        save(rec,dict(at=now(),signature=signature,identity=provenance,payload_sha256=sha(rowsfile),episodes=len(rows),complete=sum(r['complete'] for r in rows),data_edges=sum(r['termination']=='data_edge' for r in rows),wall_s=time.perf_counter()-tick))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=(*ARMS,'endpoint','los'));p.add_argument('seed',type=int);p.add_argument('--stage',required=True,choices=('budget','variance'));p.add_argument('--steps',required=True,type=int)
    a=p.parse_args();run(a.arm,a.seed,a.stage,a.steps)
