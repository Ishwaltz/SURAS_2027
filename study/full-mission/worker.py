"""E38 bounded learner/checkpoint evaluator, portable and independent per task."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import argparse,contextlib,datetime,hashlib,importlib.metadata,inspect,json,math,pickle,platform,random,shutil,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor/study'))
import numpy as np
import torch,gymnasium as gym
from stable_baselines3 import SAC
import train as state_io
if os.environ.get('AUV_E38_STUDY_DIR') and Path(os.environ['AUV_E38_STUDY_DIR']).resolve()!=(ROOT/'vendor/study').resolve():raise RuntimeError('Alternate study source is not permitted by the worker')
from mission_env import MissionEnv,trajectory,OceanStore
import mission_env
CASE_SHA='52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724'
WIDTH={'narrow':.5,'broad':math.pi};MARKS=[100000,250000,500000,1000000]
HP=dict(policy_kwargs={'net_arch':[64,64]},learning_rate=3e-4,buffer_size=50000,learning_starts=500,batch_size=128,gamma=.99,tau=.005,train_freq=1,gradient_steps=1)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def event(out,kind,**fields):
    with (out/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(at=now(),event=kind,**fields),allow_nan=False)+'\n')
@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if sys.platform=='win32':
            import msvcrt
            if path.stat().st_size==0:f.write(b'0');f.flush()
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if sys.platform=='win32':f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def runtime(device):return dict(host=platform.node(),platform=platform.platform(),python=sys.version,packages={p:importlib.metadata.version(p) for p in ['torch','numpy','scipy','stable-baselines3','gymnasium','cloudpickle']},device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,precision='float32 policy/float64 archived dynamics; no AMP or TF32',threads=1)
def configure(device):
    assert mission_env.configure_study()=={name:sha(ROOT/'vendor/study'/(name+'.py')) for name in ['field_errors','vehicle','ocean','navigation']},'Loaded study hashes differ from vendored source'
    for name in ['field_errors','vehicle','ocean','navigation','train']:assert Path(sys.modules[name].__file__).resolve()==(ROOT/'vendor/study'/(name+'.py')).resolve(),'Unexpected loaded module path'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in selected isolated runtime')
def data_identity(base,split):
    base=Path(base).resolve()
    if any(x in str(base).lower() for x in ['final-test','final_test','final-data']):raise ValueError('Forbidden data path')
    name='training_manifest.json' if split=='train' else 'manifest.json';manifest=base/name;obj=read(manifest)
    assert obj['blocks'] and all(r['split']==split for r in obj['blocks'])
    files={name:sha(manifest)}
    for r in obj['blocks']:
        p=(base/r['cache']).resolve();assert p.is_relative_to(base) and sha(p)==r['sha256'];files[r['cache']]=r['sha256']
    return files
def sources():return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted([ROOT/'worker.py',ROOT/'mission_env.py',ROOT/'protocol_spec.json',ROOT/'PROTOCOL.md',*(ROOT/'vendor/study').glob('*.py')])}
def frozen():
    f=read(ROOT/'SOURCE-FREEZE.json')
    for name,h in f['files'].items():
        if sha(ROOT/name)!=h:raise ValueError('Frozen source changed: '+name)
    return sha(ROOT/'SOURCE-FREEZE.json')
def allocation(arm,seed,device):
    p=read(ROOT/'plan.json');assert p['seeds']==list(range(71001,71031)) and p['arms']==['narrow','broad'] and seed in p['seeds'] and arm in WIDTH
    assert len(p['allocation'])==30 and sorted(r['seed'] for r in p['allocation'])==p['seeds']
    item=next(r for r in p['allocation'] if r['seed']==seed)
    assert item['host']==platform.node() and item['device']==device,'Wrong host/backend assignment'
    assert p['budget']==1000000 and p['case_sha256']==CASE_SHA
    approval=read(ROOT/'APPROVED-FOR-TRAINING.json')
    assert approval['approved'] and approval['source_freeze_sha256']==frozen() and approval['plan_sha256']==sha(ROOT/'plan.json') and approval['protocol_sha256']==sha(ROOT/'PROTOCOL.md')
    assert runtime(device)==item['runtime_identity'],'Runtime drift from measured assignment'
    for ref in approval['required_receipts']:
        assert sha(ROOT/ref['path'])==ref['sha256'],'Changed preflight/benchmark approval receipt'
    return item,sha(ROOT/'plan.json')
def tensor_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.policy.state_dict().items()):
        assert torch.isfinite(tensor).all(),'Nonfinite learned tensor'
        h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if hasattr(model,'log_ent_coef') and model.log_ent_coef is not None:h.update(model.log_ent_coef.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def resolved_configuration(model):
    defaults={name:(p.default if p.default is None or isinstance(p.default,(str,int,float,bool)) else repr(p.default)) for name,p in inspect.signature(SAC.__init__).parameters.items() if p.default is not inspect.Parameter.empty}
    return dict(constructor_defaults=defaults,learning_rate=model.learning_rate,buffer_size=model.buffer_size,batch_size=model.batch_size,learning_starts=model.learning_starts,tau=model.tau,gamma=model.gamma,gradient_steps=model.gradient_steps,train_freq=dict(frequency=model.train_freq.frequency,unit=model.train_freq.unit.value),policy=str(model.policy),ent_coef=model.ent_coef,target_entropy=model.target_entropy,target_update_interval=model.target_update_interval,use_sde=model.use_sde,device_type=model.device.type)
class Journal(gym.Wrapper):
    def __init__(self,env,out):super().__init__(env);self.out=str(Path(out).resolve());self.total_reward=0.
    def reset(self,**kw):
        self.total_reward=0.;obs,info=self.env.reset(**kw)
        with (Path(self.out)/'resets.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(at=now(),scenario=self.env.scenario,metadata=self.env._reset_metadata),allow_nan=False)+'\n')
        return obs,info
    def step(self,action):
        obs,reward,done,trunc,info=self.env.step(action);self.total_reward+=float(reward)
        if done or trunc:
            with (Path(self.out)/'training-episodes.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(at=now(),scenario=self.env.scenario,reward=self.total_reward,termination=info['termination_cause'],gates=info['gates'],elapsed_s=info['elapsed_s'],effort=info['effort'],path_m=info['path_m']),allow_nan=False)+'\n')
        return obs,reward,done,trunc,info
def commit(model,out,signature,mark=False):
    # Original helper removes only older rolling recovery folders from this run.
    # Verify every recursive-deletion target absolutely inside this new run first.
    out=out.resolve();assert out.is_relative_to(ROOT.resolve()) and not out.is_symlink()
    for old in out.glob('recovery-*'):
        assert old.resolve().is_relative_to(out) and not old.is_symlink()
    n=model.num_timesteps;checkpoint=out/f'checkpoint-{n}.json';policy=out/f'policy-{n}.zip';already=False;weights=tensor_hash(model) if mark else None
    if mark and checkpoint.exists():
        old=read(checkpoint);assert old['signature']==signature and old['steps']==n and old['updates']==model._n_updates and old['policy_sha256']==sha(policy) and old['model_tensor_sha256']==weights,'Immutable retained checkpoint differs'
        already=True
    elif mark and policy.exists():
        orphan=out/f'uncommitted-policy-{n}-{time.time_ns()}.zip';assert policy.resolve().is_relative_to(out) and orphan.resolve().is_relative_to(out)
        event(out,'preserved_uncommitted_policy',steps=n,sha256=sha(policy),destination=orphan.name);policy.rename(orphan)
    state_io.save_state(model,out,mark and not already,signature)
    latest=read(out/'latest.json');directory=out/latest['directory']
    save(out/'recovery-integrity.json',dict(latest=latest,files={p.name:sha(p) for p in directory.iterdir() if p.is_file()},reset_bytes=(out/'resets.jsonl').stat().st_size if (out/'resets.jsonl').exists() else 0))
    if mark and not already:save(checkpoint,dict(at=now(),steps=n,updates=model._n_updates,policy_sha256=sha(policy),signature=signature,model_tensor_sha256=weights))
def restore(out,signature,device):
    rec=read(out/'recovery-integrity.json');latest=read(out/'latest.json');assert rec['latest']==latest
    directory=out/latest['directory'];assert directory.resolve().is_relative_to(out.resolve())
    assert rec['files']=={p.name:sha(p) for p in directory.iterdir() if p.is_file()}
    log=out/'resets.jsonl';extent=rec['reset_bytes']
    if log.exists():
        assert log.stat().st_size>=extent
        if log.stat().st_size>extent:
            with log.open('r+b') as f:
                f.seek(extent);(out/f'uncommitted-resets-{time.time_ns()}.jsonl').write_bytes(f.read());f.truncate(extent)
    return state_io.load_state(out,signature,device)
def model_new(args,out):return SAC('MlpPolicy',Journal(MissionEnv(args.train_data,'train',args.seed,WIDTH[args.arm]),out),seed=args.seed,device=args.device,verbose=0,**HP)
def train_worker(args):
    scientific=args.command=='train';configure(args.device)
    if scientific:
        assigned,plan_sha=allocation(args.arm,args.seed,args.device);source_sha=frozen();out=ROOT/'runs'/f'{args.arm}-{args.seed}';limit=1000000
    else:
        assert args.seed not in range(71001,71031);out=ROOT/'benchmarks'/args.label/f'{args.arm}-{args.seed}-{args.device}';limit=args.steps;source_sha=None;plan_sha=None
    out.mkdir(parents=True,exist_ok=True);start_wall=time.perf_counter()
    identity=dict(arm=args.arm,seed=args.seed,budget=limit,half_width=WIDTH[args.arm],hp=HP,training_data=data_identity(args.train_data,'train'),runtime=runtime(args.device),sources=sources(),source_freeze_sha256=source_sha,plan_sha256=plan_sha,scientific=scientific)
    if scientific:
        approval=read(ROOT/'APPROVED-FOR-TRAINING.json');assert identity['training_data']==approval['data']['train']
        assert identity['training_data']['training_manifest.json']==read(ROOT/'protocol_spec.json')['training_contexts']['training_manifest_sha256']
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    with lock(out/'training.lock'):
        if (out/'provenance.json').exists():assert read(out/'provenance.json')['signature']==signature
        else:save(out/'provenance.json',dict(signature=signature,identity=identity))
        if (out/'finished.json').exists():
            done=read(out/'finished.json');assert done['steps']==limit and done['updates']==max(0,limit-500) and done['signature']==signature
            if scientific:
                for mark in MARKS:
                    cp=read(out/f'checkpoint-{mark}.json');assert cp['signature']==signature and cp['policy_sha256']==sha(out/f'policy-{mark}.zip')
            return
        if (out/'latest.json').exists():model=restore(out,signature,args.device);event(out,'resumed',steps=model.num_timesteps)
        else:
            assert not (out/'events.jsonl').exists(),'Uncommitted startup requires explicit review'
            model=model_new(args,out);model.save(out/'policy-0.zip');commit(model,out,signature)
            event(out,'created',steps=0,runtime=identity['runtime'])
        # Resolve all library defaults from the concrete model before outcomes.
        resolved=resolved_configuration(model)
        if scientific:assert resolved==assigned['resolved_configuration'],'Resolved SAC defaults drifted'
        save(out/'resolved-configuration.json',resolved)
        training_wall=0.;learning_wall=0.;learning_decisions=0
        while model.num_timesteps<limit:
            begin=model.num_timesteps;stop=min([m for m in MARKS if m>begin]+[limit,(begin//5000+1)*5000])
            if begin<500<stop:stop=500
            tick=time.perf_counter();before=model._n_updates
            model.learn(stop-begin,reset_num_timesteps=False,progress_bar=False,log_interval=None)
            elapsed=time.perf_counter()-tick;training_wall+=elapsed
            assert model.num_timesteps==stop and model._n_updates==max(0,stop-500)
            if begin>=500:learning_wall+=elapsed;learning_decisions+=stop-begin
            tick=time.perf_counter()
            if stop in MARKS or stop==limit or stop%25000==0:commit(model,out,signature,mark=scientific and stop in MARKS)
            save_wall=time.perf_counter()-tick
            event(out,'learning',start=begin,steps=stop,updates=model._n_updates,new_updates=model._n_updates-before,wall_s=elapsed,save_wall_s=save_wall)
            save(out/'status.json',dict(at=now(),phase='complete' if stop==limit else 'training',steps=stop,updates=model._n_updates,budget=limit,device=args.device))
        result=dict(at=now(),arm=args.arm,seed=args.seed,steps=model.num_timesteps,updates=model._n_updates,training_wall_s=training_wall,learning_wall_s=learning_wall,learning_decisions=learning_decisions,total_wall_s=time.perf_counter()-start_wall,signature=signature,scientific=scientific,device=args.device,final_rss_bytes=__import__('psutil').Process().memory_info().rss,gpu_peak_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else 0,model_tensor_sha256=tensor_hash(model),replay_sha256=hashlib.sha256(b''.join(getattr(model.replay_buffer,k).tobytes() for k in ['observations','next_observations','actions','rewards','dones'])).hexdigest())
        save(out/'finished.json',result);print(json.dumps(result),flush=True)
def evaluate(args):
    configure('cpu');assert args.seed in range(71001,71031) and args.steps in [500000,1000000];source_sha=frozen()
    cases_file=Path(args.cases);assert sha(cases_file)==CASE_SHA
    cases=read(cases_file);assert len(cases)==1536 and all(c['scope']=='development' for c in cases)
    data=data_identity(args.dev_data,'development')
    model_path=Path(args.policy);checkpoint_path=model_path.with_name(f'checkpoint-{args.steps}.json');checkpoint=read(checkpoint_path);provenance_path=model_path.parent/'provenance.json';provenance=read(provenance_path);ident=provenance['identity']
    assert hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()==provenance['signature']==checkpoint['signature']
    assert (ident['arm'],ident['seed'],ident['budget'],ident['half_width'],ident['scientific'])==(args.arm,args.seed,1000000,WIDTH[args.arm],True),'Checkpoint training identity differs'
    assert ident['source_freeze_sha256']==source_sha and ident['plan_sha256']==sha(ROOT/'plan.json') and ident['hp']==HP
    approval=read(ROOT/'APPROVED-FOR-TRAINING.json');assert approval['approved'] and approval['source_freeze_sha256']==source_sha and approval['plan_sha256']==sha(ROOT/'plan.json') and data==approval['data']['development']
    store=OceanStore(args.dev_data,splits=('development',))
    assert sha(model_path)==checkpoint['policy_sha256'] and checkpoint['steps']==args.steps and checkpoint['updates']==args.steps-500
    invocation=dict(arm=args.arm,seed=args.seed,steps=args.steps,policy_sha256=sha(model_path),checkpoint_sha256=sha(checkpoint_path),provenance_sha256=sha(provenance_path),source_freeze_sha256=source_sha,plan_sha256=sha(ROOT/'plan.json'),case_sha256=CASE_SHA,data=data)
    model=SAC.load(model_path,device='cpu');assert (model.seed,model.num_timesteps,model._n_updates)==(args.seed,args.steps,args.steps-500)
    out=ROOT/'evaluation';out.mkdir(exist_ok=True);payload=out/f'{args.arm}-{args.seed}-{args.steps}.jsonl';receipt=payload.with_suffix('.receipt.json')
    with lock(payload.with_suffix('.lock')):
        if receipt.exists():
            old=read(receipt);assert old['raw_sha256']==sha(payload) and old['invocation']==invocation,'Stale evaluation receipt'
            return
        tmp=payload.with_suffix('.partial');completed=0;tick=time.perf_counter()
        with tmp.open('w',encoding='utf8') as f:
            for c in cases:
                gen=trajectory(store,c);obs,_,done,info=next(gen);decisions=0;ret=0.
                while not done:
                    action=model.predict(obs,deterministic=True)[0];obs,reward,done,info=gen.send(action);ret+=reward;decisions+=1
                row=dict(case=c['id'],location=c['location'],date=c['date'],route=c['route'],residual=c['residual'],arm=args.arm,seed=args.seed,steps=args.steps,complete=info['complete'],termination=info['termination'],gates=info['gates'],decisions=decisions,return_sum=ret,elapsed_s=info['elapsed_s'],effort=info['effort'],tracking_rms_m=info['cross_track_rms_m'],legs=info['legs'],path_m=info['path_m'],tracking_max_m=info['cross_track_max_m'])
                ref=sum(math.dist(a,b) for a,b in zip(c['points'],c['points'][1:]))/1000
                row.update(reference_route_km=ref,spent_effort_s_per_reference_km=row['effort']/ref,completed_cost_effort_s_per_reference_km=row['effort']/ref if row['complete'] else None,remaining_mission_effort_s=max(0,911.25-row['effort']))
                assert row['termination']!='data_edge' and len(row['legs'])<=9
                assert sum(l['cause']=='success' for l in row['legs'])==row['gates']
                assert abs(sum(l['effort'] for l in row['legs'])-row['effort'])<1e-7
                assert row['effort']<=911.355001 and all(l['elapsed_s']<=135.0000001 for l in row['legs'])
                f.write(json.dumps(row,allow_nan=False)+'\n');completed+=row['complete']
        tmp.replace(payload)
        save(receipt,dict(at=now(),arm=args.arm,seed=args.seed,steps=args.steps,cases=1536,completed=completed,failures=1536-completed,raw_sha256=sha(payload),invocation=invocation,runtime=runtime('cpu'),wall_s=time.perf_counter()-tick,all_failures_retained=True,final_test_access=False))
        print(json.dumps(dict(task=payload.stem,cases=1536,completed=completed,wall_s=time.perf_counter()-tick)),flush=True)
def restore_check(args):
    configure(args.device);assert args.seed not in range(71001,71031)
    out=ROOT/'preflight'/f'restore-{args.device}-{args.seed}';out.mkdir(parents=True,exist_ok=False)
    model=model_new(args,out);model.learn(600,progress_bar=False);commit(model,out,'preflight')
    model.learn(20,reset_num_timesteps=False,progress_bar=False)
    expected={k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()};buffer=model.replay_buffer.observations.copy();obs=model._last_obs.copy();updates=model._n_updates
    restored=restore(out,'preflight',args.device);restored.learn(20,reset_num_timesteps=False,progress_bar=False)
    assert all(torch.equal(v,restored.policy.state_dict()[k].cpu()) for k,v in expected.items()),'Restored learning tensors differ'
    assert np.array_equal(buffer,restored.replay_buffer.observations) and np.array_equal(obs,restored._last_obs) and restored._n_updates==updates
    result=dict(at=now(),passed=True,device=args.device,steps=620,updates=updates,policy_tensors=len(expected),runtime=runtime(args.device),sources=sources())
    save(out/'RESULT.json',result);print(json.dumps({k:v for k,v in result.items() if k!='sources'}),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','benchmark','evaluate','restore-check']);p.add_argument('--arm',choices=list(WIDTH),required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--train-data');p.add_argument('--dev-data');p.add_argument('--cases');p.add_argument('--policy');p.add_argument('--steps',type=int,default=5000);p.add_argument('--label',default='unregistered');args=p.parse_args()
    try:
        if args.command in ['train','benchmark']:train_worker(args)
        elif args.command=='evaluate':evaluate(args)
        else:restore_check(args)
    except BaseException as exc:
        print(json.dumps(dict(at=now(),error=type(exc).__name__,message=str(exc))),file=sys.stderr,flush=True);raise
