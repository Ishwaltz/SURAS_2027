"""E35-only writes and frozen source/data/protocol identities."""
from pathlib import Path
import hashlib,json,sys
sys.dont_write_bytecode=True
EXT=Path(__file__).resolve().parent
_candidates=[EXT.parent,EXT.parents[1]/'development-20261122/delivery-current-study/full-evidence']
BASE=next(p for p in _candidates if (p/'common.py').is_file() and (p/'development-cases.json').is_file())
E34=BASE/'uniform-heading-v1'
if not (E34/'uniform_env.py').is_file():E34=EXT.parents[1]/'development-20261122/uniform-heading-v1'
sys.path.insert(0,str(BASE))
import common as base
from common import read,save,sha,now,run_lock,verify_recovery,rollback_reset_tail,recovery_receipt,verify_evaluation_receipt

def plan():
    frozen=read(EXT/'PROTOCOL-FREEZE.json')
    for name,digest in frozen['files'].items():
        if sha(EXT/name)!=digest:raise ValueError('E35 frozen file changed: '+name)
    p=read(EXT/'plan.json')
    if p['seeds']!=list(range(71001,71031)) or p['widths_deg']!=[45,90,135] or p['budget']!=1000000:raise ValueError('Unapproved allocation')
    if p['evaluation_checkpoints']!=[500000,1000000] or p['retained_checkpoints']!=[100000,250000,500000,1000000]:raise ValueError('Unapproved checkpoints')
    if p['final_test_access_allowed'] or p['new_case_generation_allowed']:raise ValueError('Forbidden scope')
    if sha(BASE/'development-cases.json')!=p['case_sha256']:raise ValueError('Development cases changed')
    for name,digest in p['base_files'].items():
        if sha(BASE/name)!=digest:raise ValueError('Original source changed: '+name)
    for name,digest in p['e34_source_files'].items():
        if sha(E34/name)!=digest:raise ValueError('E34 source changed: '+name)
    return p

def identity(cfg,data_dir,split,extra=()):
    plan();old=[];new=[]
    for raw in extra:
        path=Path(raw).resolve()
        if path.is_relative_to(EXT):new.append(path)
        else:old.append(path)
    _,record=base.identity(cfg,data_dir,split,old)
    record['scope']='E35-descriptive-heading-width-development-only-v1'
    record['protocol_freeze_sha256']=sha(EXT/'PROTOCOL-FREEZE.json')
    record['new_artifacts']={p.relative_to(EXT).as_posix():sha(p) for p in new}
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest(),record

def arm_name(width):
    if width not in (45,90,135):raise ValueError('Unapproved width')
    return f'width{width:03d}'

def training_config(width,seed):
    p=plan()
    if seed not in p['seeds']:raise ValueError('Unapproved seed')
    hp=read(base.STUDY/'frozen.json')['sac']
    if hp!=p['sac']:raise ValueError('SAC configuration changed')
    return dict(arm=arm_name(width),half_width_deg=width,seed=seed,stage='variance',budget=p['budget'],device='cpu',sac=hp,
        split='train',marks=p['retained_checkpoints'],external_truncation='zero terminal bonus; last valid state')

def checkpoint(width,seed,steps):
    p=plan()
    if steps not in p['retained_checkpoints']:raise ValueError('Unapproved checkpoint')
    cfg=training_config(width,seed);run=EXT/'runs/variance'/f'{arm_name(width)}-{seed}'
    if read(run/'config.json')!=cfg:raise ValueError('Wrong training configuration')
    sig,_=identity(cfg,BASE/'training-data','train',[base.SNAP/'revision/reviewer-response/entry-bank.json'])
    prov=read(run/'provenance.json');commit=read(run/f'checkpoint-{steps}.json');policy=run/f'policy-{steps}.zip'
    if prov['signature']!=sig or commit['signature']!=sig:raise ValueError('Training identity mismatch')
    if commit['steps']!=steps or commit['updates']!=steps-500 or commit['policy_sha256']!=sha(policy):raise ValueError('Uncommitted or altered checkpoint')
    return run,policy,sig

def commit_current_milestone(out,steps,updates,signature):
    """Repair only a verified current milestone; reject conflicting historical commitments."""
    latest=read(out/'latest.json');source=out/latest['directory'];policy=out/f'policy-{steps}.zip'
    if latest['steps']!=steps or read(source/'state.json')['updates']!=updates:raise ValueError('Milestone recovery differs')
    if sha(policy)!=sha(source/'policy.zip'):raise ValueError('Milestone and full-recovery weights differ')
    fields=dict(steps=steps,updates=updates,policy_sha256=sha(policy),signature=signature)
    target=out/f'checkpoint-{steps}.json'
    if target.exists():
        previous=read(target)
        if any(previous.get(k)!=v for k,v in fields.items()):raise ValueError('Conflicting existing checkpoint commitment')
    else:save(target,dict(**fields,at=now()))
