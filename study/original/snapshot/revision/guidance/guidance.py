"""Reproduce the speed-only guidance sweep from the archived study and held-out ocean data."""
from pathlib import Path
from math import atan2, hypot
from datetime import datetime
import hashlib
import importlib.util
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "outputs/study"
AUDIT = ROOT / "outputs/paper-audit"
sys.path.insert(0, str(STUDY))
from cases import make_case, FieldFactory, explicit_only, NavigationEnv, outcome
from navigation import baseline_action
from ocean import OceanStore

SPEEDS = [1.0, 1.25, 1.5, 1.65, 1.8, 1.95, 2.1, 2.25, 2.4]
SEEDS = [101, 202, 303, 404, 505]
def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def save(p, value):
    temp = p.with_suffix(".partial")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(p)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def guidance(obs, speed):
    gx,gy = obs[:2]
    length = hypot(gx,gy)
    if length == 0:
        return np.array([0.,-1.],dtype=np.float32)
    forward = speed*gx/length - float(obs[6])*2.5
    starboard = speed*gy/length - float(obs[7])*2.5
    fin = np.clip(4.5*atan2(starboard,forward)-3*float(obs[8]),-1.,1.)
    target = min(2.4,hypot(forward,starboard))
    measured = hypot(float(obs[4]-obs[6]), float(obs[5]-obs[7]))*2.5
    fraction = np.clip(target/2.5+.16*(target-measured),.12,1.)
    return np.array([fin, 2*fraction-1.],dtype=np.float32)

def acquire():
    target = HERE/"test-data"
    spec = importlib.util.spec_from_file_location("archive_fetch",STUDY/"data/acquire.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.BLOCKS = {"test":["07-30","08-20","09-10"]}
    mod.fetch(target)
    meta = read(target/"manifest.json")
    meta["split_reason"]="Three additional events specified in the conventional guidance protocol."
    save(target/"manifest.json",meta)
    store = OceanStore(target,splits=("test",))
    cfg = read(STUDY/"frozen.json")
    previous = read(STUDY/"cases-main.json")+read(AUDIT/"supplement-results/fresh-cases.json")
    cases=[]
    for hidx,h in enumerate(["short","long"]):
        for di,block in enumerate(store.blocks("test")):
            for i in range(30):
                rng=np.random.default_rng(np.random.SeedSequence([21112026,hidx,di,i]))
                cases.append(make_case(store,cfg,rng,"test",h,block,"HPG","guidance-revision",di*30+i))
    for attr in ["scenario","field_seed","block"]:
        assert not ({c[attr] for c in previous}&{c[attr] for c in cases})
    file=HERE/"test-cases.json"
    if file.exists():assert read(file)==cases
    save(file,cases)
    print("verified",len(cases),sha(file),flush=True)

def run(stage):
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    if stage=="test":
        assert (HERE/"selected.json").is_file()
        path=HERE/"test-data"
        cases=read(HERE/"test-cases.json")
    else:
        path=STUDY/"data"
        cases=[c for c in read(STUDY/"cases-main.json") if c["purpose"]=="validation"]
    assert len(cases)==(180 if stage=="test" else 80)
    env=NavigationEnv(explicit_only,FieldFactory({"data_dir":str(path)},splits=(stage,)))
    dest=HERE/stage
    dest.mkdir(exist_ok=True)
    for kind,value in [("guide",s) for s in SPEEDS]+[("sac",s) for s in SEEDS]:
        file=dest/f"{kind}-{value}.csv"
        if file.exists():
            assert len(pd.read_csv(file))==len(cases)
            continue
        policy=None
        policy_hash=sha(Path(__file__))
        if kind=="sac":
            base=STUDY/"results/main" if value<400 else AUDIT/"supplement-results/runs/new"
            p=base/f"HPG-{value}"/"policy-100000.zip"
            policy_hash=sha(p)
            policy=SAC.load(p,device="cpu")
        rows=[]
        for c in cases:
            obs,_=env.reset(options={"scenario":c})
            while True:
                action=guidance(obs,value) if policy is None else policy.predict(obs,deterministic=True)[0]
                if kind=="guide" and value==1.5:
                    np.testing.assert_array_equal(action,baseline_action(obs))
                obs,_,done,end,info=env.step(action)
                if done or end:break
            rows.append(dict(kind=kind,value=value,scenario=c["scenario"],block=c["block"],horizon=c["horizon"],
                             source_sha256=policy_hash,**outcome(info)))
        temp=file.with_suffix(".partial")
        pd.DataFrame(rows).to_csv(temp,index=False)
        temp.replace(file)
        print(datetime.now().astimezone().isoformat(timespec="seconds"),stage,kind,value,len(rows),flush=True)

def read_stage(stage):
    data=pd.concat([pd.read_csv(p) for p in (HERE/stage).glob("*.csv")],ignore_index=True)
    assert len(data)==(80 if stage=="validation" else 180)*14
    assert not data.duplicated(["kind","value","scenario"]).any()
    return data

def paired(data):
    keys=["scenario","block","horizon"]
    sac=data[data.kind.eq("sac")]
    guide=data[data.kind.eq("guide")]
    p=guide.merge(sac,on=keys,suffixes=("_g","_s"))
    assert len(p)==len(guide)*5
    p["joint"]=p.success_g.eq(1)&p.success_s.eq(1)
    for col in ["success","effort","elapsed_s","saturation","path_length_m"]:
        p[col]=p[col+"_g"]-p[col+"_s"]
        if col!="success":p.loc[~p.joint,col]=np.nan
    cells=p.groupby(["value_g","value_s","horizon","block"])[["success","effort","elapsed_s","saturation","path_length_m"]].mean()
    assert cells.notna().all().all()
    return p,cells.reset_index()

def select():
    d=read_stage("validation")
    rates=d[d.kind.eq("guide")].groupby(["value","horizon"]).success.mean().unstack()
    _,c=paired(d)
    z=c[c.horizon.eq("long")].groupby("value_g")[["effort","elapsed_s"]].mean().join(rates)
    z.to_csv(HERE/"validation-choices.csv")
    feasible=z[z[["short","long"]].min(axis=1)>=.8]
    effort=feasible[feasible.effort<=0].sort_values("elapsed_s",kind="stable")
    fast=feasible[feasible.elapsed_s<=0].sort_values("effort",kind="stable")
    decision=dict(locked=datetime.now().astimezone().isoformat(timespec="seconds"),
                  primary_speed=float(effort.index[0]) if len(effort) else None,
                  secondary_speed=float(fast.index[0]) if len(fast) else None,
                  protocol_sha256=sha(HERE/"PROTOCOL.md"),selection_input_hashes={p.name:sha(p) for p in (HERE/"validation").glob("*.csv")})
    out=HERE/"selected.json"
    if out.exists():
        old=read(out)
        assert all(old[k]==v for k,v in decision.items() if k!="locked")
    else:save(out,decision)
    print(z.to_string(),read(out)["primary_speed"],read(out)["secondary_speed"],flush=True)

if __name__=="__main__":
    if sys.argv[1]=="acquire":acquire()
    elif sys.argv[1]=="validation":
        run("validation")
        select()
    elif sys.argv[1]=="test":run("test")
