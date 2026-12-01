"""Isolated extension identity; base release and final data remain untouched."""
from pathlib import Path
import hashlib,json,sys
EXT=Path(__file__).resolve().parent
BASE=EXT.parent
sys.path.insert(0,str(BASE))
import common as base
from common import read,save,sha,now,run_lock,verify_recovery,rollback_reset_tail,recovery_receipt,verify_evaluation_receipt

def plan():
    p=read(EXT/'plan.json')
    if p['seeds']!=list(range(71001,71031)) or p['budget']!=1000000 or p['evaluation_checkpoints']!=[500000,1000000]:raise ValueError('Unapproved allocation')
    if p['final_test_access_allowed'] or p['case_sha256']!=sha(BASE/'development-cases.json'):raise ValueError('Case/scope mismatch')
    for name,digest in p['base_files'].items():
        if sha(BASE/name)!=digest:raise ValueError('Baseline changed: '+name)
    for name,digest in p['extension_files'].items():
        if sha(EXT/name)!=digest:raise ValueError('Extension changed after lock: '+name)
    return p

def identity(cfg,data_dir,split,extra=()):
    p=plan()
    _,record=base.identity(cfg,data_dir,split,extra)
    record['scope']='uniform-heading-development-extension-v1'
    record['extension_files']={name:sha(EXT/name) for name in p['extension_files']}
    record['extension_plan_sha256']=sha(EXT/'plan.json')
    return hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest(),record
