"""Single preregistered calibration attempt; reads existing rows, never simulates AUVs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from datetime import datetime,timezone
import csv,gzip,hashlib,json,math,time
import numpy as np
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
PREP=HERE.parent
DEV=PREP.parent/'development-20261122'
BASE=DEV/'delivery-current-study/full-evidence'
UNI=DEV/'uniform-heading-v1'
SOURCE=PREP/'phase1/run-20261125T155954/all-leg-entries.csv.gz'
COUNT=20000
ROOT=202611261330
ARMS=('heading','rest','uniform')
STEPS=(500000,1000000)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def save_new(p,obj):
    with Path(p).open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')

def linear(z,s,b):
    """Exact Var(S' Z B) for multinomial seed and stratified-block resampling."""
    gs=b@z.T;gb=s@z
    mean=np.sum(s*gs,axis=1)
    variance=np.maximum(0.,np.sum(s*gs*gs,axis=1)-mean*mean)/30
    for h in range(4):
        sl=slice(h*48,(h+1)*48);q=b[:,sl]*4;zh=z[:,sl]
        mh=np.sum(q*gb[:,sl],axis=1)
        vb=np.maximum(0.,np.sum(q*gb[:,sl]**2,axis=1)-mh*mh)
        zq=q@zh.T
        avg_row_var=np.sum(s*(q@(zh*zh).T-zq*zq),axis=1)
        interaction=np.maximum(0.,avg_row_var-vb)
        variance+=vb/(16*48)+interaction/(16*30*48)
    return mean,np.maximum(0.,variance)

def stats(item,s,b):
    m,v=linear(item['numerator'],s,b)
    if item['kind']=='linear':return m,np.sqrt(v),np.ones(len(m),bool)
    d,_=linear(item['denominator'],s,b)
    theta=np.divide(m,d,out=np.full(len(m),np.nan),where=d>0)
    # Direct centered influence computation avoids subtracting almost equal count variances.
    z=np.divide(item['numerator'][None]-theta[:,None,None]*item['denominator'][None],d[:,None,None],
        out=np.full((len(s),30,192),np.nan),where=d[:,None,None]>0)
    gs=np.einsum('bij,bj->bi',z,b);gb=np.einsum('bi,bij->bj',s,z)
    mean=np.sum(s*gs,axis=1);variance=np.sum(s*(gs-mean[:,None])**2,axis=1)/30
    for h in range(4):
        sl=slice(h*48,(h+1)*48);q=b[:,sl]*4;zh=z[:,:,sl]
        mh=np.sum(q*gb[:,sl],axis=1);zq=np.einsum('bij,bj->bi',zh,q)
        vb=np.sum(q*(gb[:,sl]-mh[:,None])**2,axis=1)
        interaction=zh-zq[:,:,None]-gb[:,None,sl]+mh[:,None,None]
        vi=np.einsum('bi,bj,bij->b',s,q,interaction*interaction)
        variance+=vb/(16*48)+vi/(16*30*48)
    se=np.sqrt(np.maximum(0.,variance));ok=(d>0)&np.isfinite(theta)&np.isfinite(se)
    return theta,se,ok

def weights(rng,n):
    s=rng.multinomial(30,np.full(30,1/30),n)/30
    b=np.concatenate([rng.multinomial(48,np.full(48,1/48),n)/192 for _ in range(4)],axis=1)
    return s,b

def draw(item,fi,si,stage):
    rng=np.random.default_rng(np.random.SeedSequence([ROOT,fi,si,stage]))
    estimates=[];ses=[];valid=[]
    for start in range(0,COUNT,200):
        s,b=weights(rng,min(200,COUNT-start));m,se,ok=stats(item,s,b)
        estimates.append(m);ses.append(se);valid.append(ok)
    return np.concatenate(estimates),np.concatenate(ses),np.concatenate(valid)

def tensors(out):
    case_path=BASE/'development-cases.json'
    preparation=json.loads((PREP/'HASHES.json').read_text())
    recorded=preparation.get('files',preparation)
    expected=recorded['phase1/run-20261125T155954/all-leg-entries.csv.gz']
    if isinstance(expected,dict):expected=expected['sha256']
    assert sha(SOURCE)==expected,'Phase1 extraction changed after preparation freeze'
    assert sha(case_path)=='52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724'
    cases=json.loads(case_path.read_text());assert len(cases)==1536
    blocks=sorted({(c['location'],c['date']) for c in cases},key=lambda x:(x[1][:7],x[0],x[1]))
    seasons=sorted({d[:7] for _,d in blocks});assert len(blocks)==192 and len(seasons)==4
    assert [sum(d.startswith(h) for _,d in blocks) for h in seasons]==[48]*4
    bi={x:i for i,x in enumerate(blocks)};bycase={c['id']:c for c in cases}
    n={};d={};completion={};input_hashes={str(case_path):sha(case_path),str(SOURCE):sha(SOURCE)}
    for arm in ARMS:
        for step in STEPS:
            key=f'{arm}-{step}';completion[key]=np.zeros((30,192));n[key]=np.zeros((12,30,192));d[key]=np.zeros((12,30,192))
            for seed in range(71001,71031):
                root=UNI/'evaluation' if arm=='uniform' else BASE/'evaluation/variance'
                p=root/f'{arm}-{seed}-{step}.jsonl';receipt=p.with_suffix('.receipt.json')
                rec=json.loads(receipt.read_text());assert sha(p)==rec['payload_sha256']
                assert hashlib.sha256(json.dumps(rec['identity'],sort_keys=True).encode()).hexdigest()==rec['signature']
                cfg=rec['identity']['config'];assert (cfg['arm'],cfg['seed'],cfg['steps'],cfg['scope'])==(arm,seed,step,'development')
                input_hashes[str(p)]=rec['payload_sha256'];input_hashes[str(receipt)]=sha(receipt)
                seen=set();counts=np.zeros(192,int);good=0;edges=0
                for line in p.read_text().splitlines():
                    r=json.loads(line);cid=r['case'];assert cid not in seen;seen.add(cid)
                    c=bycase[cid];assert (r['arm'],r['seed'],r['steps'])==(arm,seed,step)
                    assert all(r[k]==c[k] for k in ('location','date','route','residual'))
                    assert r['complete'] in (0,1,False,True);edges+=r['termination']=='data_edge'
                    j=bi[(c['location'],c['date'])];counts[j]+=1
                    completion[key][seed-71001,j]+=int(r['complete'])/8;good+=int(r['complete'])
                assert seen==set(bycase) and np.all(counts==8) and rec['complete']==good and rec['episodes']==1536 and rec['data_edges']==edges
    with gzip.open(SOURCE,'rt',encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if r['arm'] not in ARMS:continue
            key=f"{r['arm']}-{r['steps']}";si=int(r['seed'])-71001
            angle=float(r['abs_error_deg']);captured=int(r['captured'])
            assert 0<=si<30 and math.isfinite(angle) and 0<=angle<=180 and captured in (0,1) and 1<=int(r['leg'])<=9
            c=bycase[r['case']];assert all(r[k]==str(c[k]) for k in ('location','date'))
            j=bi[(c['location'],c['date'])];k=min(11,int(angle//15))
            n[key][k,si,j]+=captured;d[key][k,si,j]+=1
    old_counts=PREP/'phase1/run-20261125T155954/per-seed-bin-counts.npz'
    expected=recorded[old_counts.relative_to(PREP).as_posix()]
    assert sha(old_counts)==(expected['sha256'] if isinstance(expected,dict) else expected)
    input_hashes[str(old_counts)]=sha(old_counts)
    with np.load(old_counts) as old:
        for key in completion:
            assert np.array_equal(d[key].sum(axis=2).T,old[key+'_counts'][0])
            assert np.array_equal(n[key].sum(axis=2).T,old[key+'_successes'][0])
    save_new(out/'INPUT-HASHES.json',input_hashes)
    arrays={}
    for key in completion:
        arrays[key+'_completion']=completion[key];arrays[key+'_captured']=n[key];arrays[key+'_entered']=d[key]
    np.savez_compressed(out/'existing-tensors.npz',**arrays)
    save_new(out/'block-order.json',[dict(location=l,date=dt,season=dt[:7]) for l,dt in blocks])
    families=[[],[],[]]
    for key in sorted(completion):families[0].append(dict(name=key,kind='linear',numerator=completion[key]))
    for step in STEPS:
        for a,b in [('heading','rest'),('uniform','rest'),('uniform','heading')]:
            families[1].append(dict(name=f'{a}-minus-{b}-{step}',kind='linear',numerator=completion[f'{a}-{step}']-completion[f'{b}-{step}']))
    for a in ARMS:families[1].append(dict(name=f'{a}-1000000-minus-500000',kind='linear',numerator=completion[f'{a}-1000000']-completion[f'{a}-500000']))
    for key in sorted(completion):
        for k in range(12):
            families[2].append(dict(name=f'{key}-bin{k*15:03d}-{(k+1)*15:03d}',kind='ratio',numerator=n[key][k],denominator=d[key][k],
                total_entries=int(d[key][k].sum()),captured=int(n[key][k].sum()),contributing_seeds=int(np.count_nonzero(d[key][k].sum(1)))))
    s=np.full((1,30),1/30);b=np.full((1,192),1/192)
    listing=[]
    for fi,items in enumerate(families):
        items.sort(key=lambda r:r['name'])
        for si,item in enumerate(items):
            m,se,ok=stats(item,s,b);item['truth']=float(m[0]) if np.isfinite(m[0]) else None
            item['observed_se']=float(se[0]) if np.isfinite(se[0]) else None;reasons=[]
            if not ok[0] or not np.isfinite(m[0]):reasons.append('no_entered_legs')
            if not np.isfinite(se[0]) or se[0]==0:reasons.append('zero_or_undefined_observed_SE')
            if item['kind']=='ratio':
                if item['total_entries']<30:reasons.append('fewer_than30_entries')
                if item['contributing_seeds']<10:reasons.append('fewer_than10_seeds')
            item['exclusion']=reasons
            listing.append(dict(family=fi,scenario=si,**{k:v for k,v in item.items() if not isinstance(v,np.ndarray)}))
    save_new(out/'scenarios-before-draws.json',listing)
    return families

def main():
    tick=time.perf_counter();freeze=json.loads((HERE/'CALIBRATION-FREEZE.json').read_text())
    assert set(freeze['files'])=={'CALIBRATION-PLAN.md','calibrate_intervals.py','audit_interval_math.py'}
    for name,digest in freeze['files'].items():assert sha(HERE/name)==digest,('changed_after_calibration_freeze',name)
    out=HERE/'calibration-attempt-1';out.mkdir() # Refuse second attempt/overwriting.
    save_new(out/'START.json',dict(at=datetime.now(timezone.utc).isoformat(),freeze_sha256=sha(HERE/'CALIBRATION-FREEZE.json'),replicates=COUNT))
    try:
        families=tensors(out);results=[]
        for fi,items in enumerate(families):
            eligible=[(si,item) for si,item in enumerate(items) if not item['exclusion']]
            fit=[];cal_arrays={};failed_draw=False
            for si,item in eligible:
                m,se,ok=draw(item,fi,si,0);error=np.abs(m-item['truth'])
                ratio=np.divide(error,se,out=np.where(error<=1e-12,0.,np.inf),where=se>0)
                ratio[~ok]=np.inf;failed_draw|=not bool(ok.all())
                q=float(np.quantile(ratio,.95,method='higher'))
                fit.append(dict(name=item['name'],scenario=si,critical=q if math.isfinite(q) else None,nonfinite_ratio=int(np.count_nonzero(~np.isfinite(ratio))),undefined_draws=int(np.count_nonzero(~ok))))
                cal_arrays[f's{si}_estimate']=m;cal_arrays[f's{si}_SE']=se
            np.savez_compressed(out/f'family-{fi}-calibration-draws.npz',**cal_arrays)
            finite=bool(fit) and all(r['critical'] is not None for r in fit)
            critical=max(r['critical'] for r in fit) if finite else None
            save_new(out/f'family-{fi}-FROZEN-FIT.json',dict(at=datetime.now(timezone.utc).isoformat(),family=fi,critical=critical,scenarios=fit,tuning_attempt=1,validation_draws_seen=0))
            validation=[];val_arrays={}
            for si,item in eligible:
                m,se,ok=draw(item,fi,si,1)
                covered=ok & np.isfinite(m) & (np.abs(m-item['truth'])<=((critical*se) if critical is not None else -np.ones(len(m)))+1e-12)
                k=int(covered.sum());lower=float(beta.ppf(.01,k,COUNT-k+1)) if k else 0.
                passed=bool(critical is not None and ok.all() and lower>=.94)
                limits=(-1.,1.) if fi==1 else (0.,1.)
                widths=np.clip(m+critical*se,*limits)-np.clip(m-critical*se,*limits) if critical is not None else None
                validation.append(dict(name=item['name'],scenario=si,covered=k,draws=COUNT,coverage=k/COUNT,exact_one_sided99_lower=lower,undefined_draws=int(np.count_nonzero(~ok)),passed=passed,
                    median_unclipped_halfwidth=float(np.nanmedian(critical*se)) if critical is not None and np.isfinite(se).any() else None,
                    clipped_width_quantiles=[float(x) for x in np.nanquantile(widths,[.05,.5,.95])] if widths is not None and np.isfinite(widths).any() else None))
                val_arrays[f's{si}_estimate']=m;val_arrays[f's{si}_SE']=se;val_arrays[f's{si}_covered']=covered
            np.savez_compressed(out/f'family-{fi}-validation-draws.npz',**val_arrays)
            passed=bool(eligible) and not failed_draw and critical is not None and all(r['passed'] for r in validation)
            result=dict(family=fi,name=['completion_means','paired_differences','conditional_gate_capture'][fi],passed=passed,critical=critical if passed else None,
                fitted_critical=critical,eligible_scenarios=len(eligible),structurally_ineligible=[r['name'] for r in items if r['exclusion']],validation=validation,
                interval_action='conditional_calibrated_pointwise_intervals_with_transfer_warning' if passed else 'omit_entire_family_no_retuning_show_counts_and_seed_dots')
            save_new(out/f'family-{fi}-RESULT.json',result);results.append(result)
            print(json.dumps(dict(family=fi,passed=passed,eligible=len(eligible),critical=critical)),flush=True)
        save_new(out/'RESULT.json',dict(at=datetime.now(timezone.utc).isoformat(),wall_s=time.perf_counter()-tick,families=results,
            scope='Conditional resampled existing finite empirical product data; DOES NOT validate the future crossed-block design.',new_training=0,new_rollouts=0,final_test_accessed=False,retuning_attempts=0))
    except BaseException as e:
        import traceback
        save_new(out/'FAILED-ATTEMPT.json',dict(at=datetime.now(timezone.utc).isoformat(),error=str(e),traceback=traceback.format_exc(),retuning_allowed=False));raise
    finally:
        files={p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}
        save_new(out/'MANIFEST.json',dict(files=files))

if __name__=='__main__':main()
