"""Exactly90 fixed-budget learners; full restore and immutable milestones."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from width_common import *
import torch
from stable_baselines3 import SAC
import train
from training import Journal
from width_env import WidthHeadingEnv

def run(width,seed,until=None):
    p=plan();budget=p['budget'];cfg=training_config(width,seed)
    limit=base.validate_limit(budget,until);hp=cfg['sac'];marks=cfg['marks']
    bank=base.SNAP/'revision/reviewer-response/entry-bank.json'
    sig,provenance=identity(cfg,BASE/'training-data','train',[bank])
    out=EXT/'runs'/cfg['stage']/f'{arm_name(width)}-{seed}'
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
            env=WidthHeadingEnv(BASE/'training-data',bank,seed,width)
            model=SAC('MlpPolicy',Journal(env,out),policy_kwargs={'net_arch':hp['layers']},learning_rate=hp['learning_rate'],buffer_size=hp['buffer_size'],learning_starts=hp['learning_starts'],batch_size=hp['batch_size'],gamma=hp['gamma'],tau=hp['tau'],train_freq=1,gradient_steps=1,seed=seed,device='cpu')
            model.save(out/'policy-0.zip');train.save_state(model,out,False,sig);recovery_receipt(out)
        if model.num_timesteps in marks:
            commit_current_milestone(out,model.num_timesteps,model._n_updates,sig)
        train.append_event(out/'events.jsonl',event='started',steps=model.num_timesteps,signature=sig)
        while model.num_timesteps<limit:
            start=model.num_timesteps;stop=min([m for m in marks if m>start]+[limit,(start//5000+1)*5000])
            tick=time.perf_counter();before=model._n_updates
            model.learn(stop-start,reset_num_timesteps=False,progress_bar=False,log_interval=None)
            if model.num_timesteps!=stop:raise RuntimeError('Interaction count differs')
            if stop in marks or stop==limit or stop%25000==0:
                train.save_state(model,out,stop in marks or stop==limit,sig);recovery_receipt(out)
                if stop in marks:commit_current_milestone(out,stop,model._n_updates,sig)
            train.append_event(out/'events.jsonl',event='learning',start=start,steps=stop,updates=model._n_updates,new_updates=model._n_updates-before,wall_s=time.perf_counter()-tick)
            save(out/'status.json',dict(at=now(),phase='complete' if stop==budget else 'training',steps=stop,updates=model._n_updates,budget=budget))
        if model.num_timesteps==budget:save(out/'finished.json',dict(at=now(),steps=model.num_timesteps,updates=model._n_updates,signature=sig))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('width',type=int,choices=[45,90,135]);a.add_argument('seed',type=int);a.add_argument('--until',type=int);v=a.parse_args();run(v.width,v.seed,v.until)
