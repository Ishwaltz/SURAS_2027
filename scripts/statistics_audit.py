"""Check the frozen interval fits, held-out resampling draws and reported bounds."""
from collections import Counter
import math
import re

import numpy as np

from support import DATA, STEPS, read, table

WIDTH = DATA / "statistics/width-study"
UNIFORM = DATA / "statistics/uniform-donor"
CALIBRATION = DATA / "statistics/calibration"

def get_arrays(name,family,tensors):
    if family==0:
        return tensors[name+'_completion'],None
    if family==2:
        base,index=re.fullmatch(r'(.+)-bin(\d+)-\d+',name).groups()
        j=int(index)//15
        return tensors[base+'_captured'][j],tensors[base+'_entered'][j]
    if name.endswith('-minus-500000'):
        a=name[:-len('-minus-500000')]
        return tensors[a+'_completion']-tensors[a.rsplit('-',1)[0]+'-500000_completion'],None
    a,b,step=re.fullmatch(r'([^-]+)-minus-([^-]+)-(\d+)',name).groups()
    return tensors[f'{a}-{step}_completion']-tensors[f'{b}-{step}_completion'],None

def estimate(name,family,tensors):
    n,d=get_arrays(name,family,tensors)
    if d is not None:
        if not d.sum(): return float('nan'),float('nan')
        mean=n.sum()/d.sum()
        z=(n-mean*d)/d.mean()
    else:
        z=n
        mean=z.mean()
    variance=z.mean(axis=1).var()/30
    for segment in np.split(z,4,axis=1):
        column=segment.mean(axis=0,keepdims=True)
        row=segment.mean(axis=1,keepdims=True)
        error=segment-row-column+segment.mean()
        variance+=column.var()/768+(error*error).mean()/23040
    return float(mean),math.sqrt(float(variance))

def binomial_lower99(n,k):
    if k==0: return 0.0
    coeff=math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    lower,upper=0.0,1.0
    for _ in range(45):
        p=(lower+upper)/2; q=1-p
        mass=math.exp(coeff+k*math.log(p)+(n-k)*math.log(q))
        tail=mass
        for i in range(k,n):
            mass*=((n-i)/(i+1))*(p/q)
            tail+=mass
        if tail<.01: lower=p
        else: upper=p
    return (lower+upper)/2

def fit_verify(cal):
    validated=[]
    for fam in read(cal/'RESULT.json')['families']:
        family=fam['family']
        fit=read(cal/f'family-{family}-FROZEN-FIT.json')
        assert fit['tuning_attempt']==1 and fit['validation_draws_seen']==0
        critical=fam['critical']
        assert fam['passed'] and len(fit['scenarios'])==len(fam['validation'])
        assert fit['critical']==critical and len(fam['validation'])==fam['eligible_scenarios']
        scenarios=[]
        with np.load(cal/f'family-{family}-calibration-draws.npz') as calib, np.load(cal/f'family-{family}-validation-draws.npz') as valid, np.load(cal/'existing-tensors.npz') as t:
            for f,v in zip(fit['scenarios'],fam['validation'],strict=True):
                assert f['name']==v['name'] and f['scenario']==v['scenario']
                truth,_=estimate(f['name'],family,t)
                key=f"s{f['scenario']}"
                m,se=calib[key+'_estimate'],calib[key+'_SE']
                abs_diff=np.abs(m-truth)
                ratios=np.divide(abs_diff,se,out=np.where(abs_diff>0,np.inf,0.),where=se>0)
                q=float(np.quantile(ratios,.95,method='higher'))
                assert len(m)==20000 and math.isclose(q,f['critical'],abs_tol=5e-9),f['name']
                m,se=valid[key+'_estimate'],valid[key+'_SE']
                assert len(m)==20000 and np.isfinite(m).all() and np.isfinite(se).all()
                covered=np.abs(m-truth)<=critical*se+1e-12
                assert np.array_equal(covered,valid[key+'_covered']),f['name']
                k=int(covered.sum()); lower=binomial_lower99(len(m),k)
                assert k==v['covered'] and lower>=.94 and math.isclose(lower,v['exact_one_sided99_lower'],abs_tol=2e-9),f['name']
                scenarios.append(dict(name=f['name'],calibration_quantile=q,coverage=k/len(m),exact_99_lower=lower))
        assert math.isclose(max(r['calibration_quantile'] for r in scenarios),critical,abs_tol=5e-9)
        validated.append(dict(family=family,name=fam['name'],critical=critical,eligible=len(scenarios),
                              coverage_min=min(x['coverage'] for x in scenarios),coverage_max=max(x['coverage'] for x in scenarios),
                              coverage_min_exact_99_lower=min(x['exact_99_lower'] for x in scenarios),scenarios=scenarios))
    return validated

def verify_experimental_intervals(cal):
    intervals=table(WIDTH/ 'intervals.csv')
    checks=Counter()
    with np.load(WIDTH/ 'analysis-tensors.npz') as arrays:
        for row in intervals:
            name=row['name']; f=int(row['family'])
            mean,se=estimate(name,f,arrays)
            if math.isfinite(mean):
                assert math.isclose(float(row['estimate']),mean,abs_tol=1e-10),name
            else:
                assert not row['estimate'],name
            if row['SE'] and math.isfinite(se):
                assert math.isclose(float(row['SE']),se,abs_tol=1e-10),name
            if not row['low']:
                assert not row['high'],name
                checks[row['interval_status']]+=1
                continue
            q=float(row['critical'])
            assert q==cal[f]['critical'] and int(row['bootstrap_replicates'])==20000
            lower_bound=-1.0 if f==1 else 0.0
            assert math.isclose(float(row['low']),max(lower_bound,mean-q*se),abs_tol=1e-10),name
            assert math.isclose(float(row['high']),min(1.0,mean+q*se),abs_tol=1e-10),name
            checks['interval_reproduced']+=1
    return dict(checks)

def verify_e34():
    src=UNIFORM
    archived=read(src/'comparison.json')['primary']
    with np.load(src/'completion-tensors.npz') as t, np.load(src/'bootstrap-weights.npz') as w:
        output={}
        for step in STEPS:
            delta=(t[f'uniform_{step}'].astype(float)-t[f'heading_{step}']).mean(axis=(3,4))
            draws=np.einsum('bi,bj,bk,ijk->b',w['seed'],w['location'],w['date'],delta,optimize=True)*100
            interval=np.quantile(draws,[.0125,.9875]).tolist()
            entry=archived[str(step)]
            assert np.allclose(interval,entry['bonferroni_two_contrast97_5_descriptive_interval_pp'],atol=1e-9)
            assert abs(delta.mean()*100-entry['difference_pp'])<1e-9
            output[step]=dict(interval_pp=interval,estimate_pp=entry['difference_pp'],draws=len(draws))
    return output


def planning():
    rows = table(DATA / "statistics/planning/power-and-margins.csv")
    eligible = [
        row for row in rows
        if row["rho"] == "0.0"
        and row["conditioning"] == "unconditional_resampled_baseline"
        and row["family"] == "single_contrast"
        and row["true_population_gap_pp"] == "0.0"
    ]
    assert [int(row["N"]) for row in eligible] == [10, 15, 20, 30]
    return {
        row["N"]: [100 * float(row[f"boundary_false_ni_bank{bank}"]) for bank in (0, 1)]
        for row in eligible
    }


def verify():
    fits = fit_verify(CALIBRATION)
    return {
        "calibration": fits,
        "width_study_intervals": verify_experimental_intervals(fits),
        "uniform_minus_donor_descriptive_bootstrap": verify_e34(),
        "planning_naive_boundary_false_noninferiority_pct": planning(),
    }
