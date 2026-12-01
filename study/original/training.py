"""Fresh development SAC runs with full dependency/data identity and bounded budgets."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,time
from common import *
import numpy as np
import torch
from stable_baselines3 import SAC
import train
from entry_training import EntryEnv
from heading_env import HeadingEnv
from route_env import RouteEnv

class Journal(train.EpisodeLog):
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs)
        train.append_event(self.out/'resets.jsonl',event='reset',scenario=self.env.unwrapped.scenario)
        return obs,info
    def step(self,action):
        obs,r,ended,trunc,info=self.env.step(action);self.total_reward+=float(r)
        if ended or trunc:
            train.append_event(self.out/'training-episodes.jsonl',event='episode',scenario=self.env.unwrapped.scenario,
                reward=self.total_reward,termination=info['termination_cause'],elapsed_s=info['elapsed_s'],
                goal_distance_m=info['goal_distance_m'],effort=info['control_effort'],gates=info.get('gates',int(info['termination_cause']=='success')))
        return obs,r,ended,trunc,info

def run(arm,seed,stage,budget,device,until=None):
    limit=validate_limit(budget,until) # Before any run mutation.
    design=read(HERE/'design.json')
    allowed=design['budget_seeds'] if stage=='budget' else design['variance_seeds'] if stage=='variance' else design['smoke_seeds']
    if arm not in ARMS or seed not in allowed:raise ValueError('Run outside locked development allocation')
    if stage=='variance' and read(HERE/'budget-lock.json')['budget']!=budget:raise ValueError('Budget is not locked')
    if stage=='budget' and budget!=design['budget_ceiling']:raise ValueError('Wrong development ceiling')
    cfg=read(STUDY/'frozen.json');hp=cfg['sac']
    cfg=dict(arm=arm,seed=seed,stage=stage,budget=budget,device=device,sac=hp,split='train',
             marks=[m for m in design['milestones'] if m<=budget],external_truncation='zero terminal bonus; last valid state')
    sig,provenance=identity(cfg,HERE/'training-data','train',extra=[SNAP/'revision/reviewer-response/entry-bank.json'])
    out=HERE/'runs'/stage/f'{arm}-{seed}'
    with run_lock(out/'training.lock'):
        if (out/'provenance.json').exists() and read(out/'provenance.json')['signature']!=sig:raise ValueError('Run provenance differs')
        save(out/'provenance.json',dict(signature=sig,identity=provenance));save(out/'config.json',cfg)
        torch.set_num_threads(1)
        if (out/'latest.json').exists():
            verify_recovery(out,sig,budget)
            if read(out/'latest.json')['steps']>limit:raise ValueError('Recovery exceeds requested stop')
            rollback_reset_tail(out);model=train.load_state(out,sig,device)
        else:
            if (out/'events.jsonl').exists():raise ValueError('Uncommitted run exists; explicit review required')
            bank=SNAP/'revision/reviewer-response/entry-bank.json'
            env=RouteEnv(HERE/'training-data','train',seed) if arm=='route' else HeadingEnv(HERE/'training-data',bank,seed) if arm=='heading' else EntryEnv(HERE/'training-data',bank,arm,seed)
            model=SAC('MlpPolicy',Journal(env,out),policy_kwargs={'net_arch':hp['layers']},learning_rate=hp['learning_rate'],
                      buffer_size=hp['buffer_size'],learning_starts=hp['learning_starts'],batch_size=hp['batch_size'],
                      gamma=hp['gamma'],tau=hp['tau'],train_freq=1,gradient_steps=1,seed=seed,device=device)
            model.save(out/'policy-0.zip');train.save_state(model,out,False,sig);recovery_receipt(out)
        train.append_event(out/'events.jsonl',event='started',steps=model.num_timesteps,signature=sig)
        while model.num_timesteps<limit:
            start=model.num_timesteps
            stop=min([m for m in cfg['marks'] if m>start]+[limit,(start//5000+1)*5000])
            tick=time.perf_counter();before=model._n_updates
            model.learn(stop-start,reset_num_timesteps=False,progress_bar=False,log_interval=None)
            if model.num_timesteps!=stop:raise RuntimeError('Interaction count differs')
            if stop in cfg['marks'] or stop==limit or stop%25000==0:
                train.save_state(model,out,stop in cfg['marks'] or stop==limit,sig);recovery_receipt(out)
            train.append_event(out/'events.jsonl',event='learning',start=start,steps=stop,updates=model._n_updates,
                new_updates=model._n_updates-before,wall_s=time.perf_counter()-tick)
            save(out/'status.json',dict(at=now(),phase='complete' if stop==budget else 'training',steps=stop,updates=model._n_updates,budget=budget))
        if model.num_timesteps==budget:save(out/'finished.json',dict(at=now(),steps=model.num_timesteps,updates=model._n_updates,signature=sig))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS);p.add_argument('seed',type=int)
    p.add_argument('--stage',choices=['budget','variance','smoke'],required=True);p.add_argument('--budget',type=int,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--until',type=int)
    a=p.parse_args();run(a.arm,a.seed,a.stage,a.budget,a.device,a.until)

