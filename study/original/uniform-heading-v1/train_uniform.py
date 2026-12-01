"""Exactly30 fixed-budget learners; full restore and immutable milestones."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from extension_common import *
import torch
from stable_baselines3 import SAC
import train
from training import Journal
from uniform_env import UniformHeadingEnv

def run(seed,smoke=False,until=None):
    p=plan();budget=1000 if smoke else p['budget']
    if seed not in ([910001] if smoke else p['seeds']):raise ValueError('Unregistered seed')
    limit=base.validate_limit(budget,until)
    hp=read(base.STUDY/'frozen.json')['sac'];marks=[budget] if smoke else p['retained_checkpoints']
    cfg=dict(arm='uniform',seed=seed,stage='smoke' if smoke else 'variance',budget=budget,device='cpu',sac=hp,split='train',marks=marks,external_truncation='zero terminal bonus; last valid state')
    bank=base.SNAP/'revision/reviewer-response/entry-bank.json'
    sig,provenance=identity(cfg,BASE/'training-data','train',[bank])
    out=EXT/'runs'/cfg['stage']/f'uniform-{seed}'
    with run_lock(out/'training.lock'):
        if (out/'provenance.json').exists() and read(out/'provenance.json')['signature']!=sig:raise ValueError('Run provenance differs')
        save(out/'provenance.json',dict(signature=sig,identity=provenance));save(out/'config.json',cfg)
        torch.set_num_threads(1)
        if (out/'latest.json').exists():
            verify_recovery(out,sig,budget)
            if read(out/'latest.json')['steps']>limit:raise ValueError('Recovery exceeds stop')
            rollback_reset_tail(out);model=train.load_state(out,sig,'cpu')
        else:
            if (out/'events.jsonl').exists():raise ValueError('Uncommitted run requires review')
            env=UniformHeadingEnv(BASE/'training-data',bank,seed)
            model=SAC('MlpPolicy',Journal(env,out),policy_kwargs={'net_arch':hp['layers']},learning_rate=hp['learning_rate'],buffer_size=hp['buffer_size'],learning_starts=hp['learning_starts'],batch_size=hp['batch_size'],gamma=hp['gamma'],tau=hp['tau'],train_freq=1,gradient_steps=1,seed=seed,device='cpu')
            model.save(out/'policy-0.zip');train.save_state(model,out,False,sig);recovery_receipt(out)
        train.append_event(out/'events.jsonl',event='started',steps=model.num_timesteps,signature=sig)
        while model.num_timesteps<limit:
            start=model.num_timesteps;stop=min([m for m in marks if m>start]+[limit,(start//5000+1)*5000])
            tick=time.perf_counter();before=model._n_updates
            model.learn(stop-start,reset_num_timesteps=False,progress_bar=False,log_interval=None)
            if model.num_timesteps!=stop:raise RuntimeError('Interaction count differs')
            if stop in marks or stop==limit or stop%25000==0:
                train.save_state(model,out,stop in marks or stop==limit,sig);recovery_receipt(out)
                if stop in marks:save(out/f'checkpoint-{stop}.json',dict(steps=stop,updates=model._n_updates,policy_sha256=sha(out/f'policy-{stop}.zip'),signature=sig,at=now()))
            train.append_event(out/'events.jsonl',event='learning',start=start,steps=stop,updates=model._n_updates,new_updates=model._n_updates-before,wall_s=time.perf_counter()-tick)
            save(out/'status.json',dict(at=now(),phase='complete' if stop==budget else 'training',steps=stop,updates=model._n_updates,budget=budget))
        if model.num_timesteps==budget:save(out/'finished.json',dict(at=now(),steps=model.num_timesteps,updates=model._n_updates,signature=sig))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('seed',type=int);a.add_argument('--smoke',action='store_true');a.add_argument('--until',type=int);v=a.parse_args();run(v.seed,v.smoke,v.until)
