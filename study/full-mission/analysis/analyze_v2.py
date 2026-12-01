"""E38 saved-row descriptive analysis; no environment import or new rollouts."""
from pathlib import Path
from collections import Counter
import csv,datetime,hashlib,importlib.metadata,json,math,statistics,time
import numpy as np
ROOT=Path(__file__).resolve().parent;STUDY=ROOT.parent;SERVER=ROOT/'server'
BASE=STUDY.parent/'development-20261122/delivery-current-study/full-evidence'
ARMS=['narrow','broad'];STEPS=[500000,1000000];SEEDS=list(range(71001,71031));GUIDES=['los','endpoint']
METRICS=['path_m','effort_s','time_s','tracking_rms_m','tracking_max_m','captured_goal_min_mean_m','failed_goal_min_m','active_goal_min_mean_m','spent_effort_per_reference_km','completed_cost_effort_per_reference_km','completed_path_excess_pct','remaining_effort_s']
MI={name:i for i,name in enumerate(METRICS)}
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
def csvwrite(name,rows):
    path=ROOT/name;path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    if path.exists():
        import io
        buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        assert path.read_bytes()==buffer.getvalue().encode('utf8'),'Refusing changed previously derived CSV';return
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def near(a,b):return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7)
def average(values):return sum(values)/len(values) if values else None
def finite_stats(values):
    values=values[np.isfinite(values)]
    return (float(values.mean()),len(values)) if len(values) else (None,0)
def subset(panel,status):
    return np.ones(1536,dtype=bool) if status=='all' else panel['success'] if status=='completed' else ~panel['success']
def cohort_counts(panels,mask):
    n=int(mask.sum())*len(panels);completed=sum(int(p['success'][mask].sum()) for p in panels)
    return dict(cohort_missions=n,cohort_completed=completed,cohort_failed=n-completed,cohort_completion_pct=100*completed/n if n else None)
def summarize(panels,masks=None):
    if masks is None:masks=[np.ones(1536,dtype=bool) for _ in panels]
    matrices=[p['values'][mask] for p,mask in zip(panels,masks)];matrix=np.concatenate(matrices) if matrices else np.empty((0,len(METRICS)))
    n=sum(int(mask.sum()) for mask in masks);success=sum(int(p['success'][mask].sum()) for p,mask in zip(panels,masks))
    out=dict(missions=n,completed=success,failed=n-success,completion_pct=100*success/n if n else None,mean_gates=average([float(v) for p,mask in zip(panels,masks) for v in p['gates'][mask]]))
    for i,name in enumerate(METRICS):
        value,count=finite_stats(matrix[:,i]);means=[finite_stats(m[:,i])[0] for m in matrices];defined=[v for v in means if v is not None]
        out[name+'_mean']=value;out[name+'_n']=count;out[name+'_equal_policy_mean']=average(defined);out[name+'_contributing_policies']=len(defined)
    return out
def parse_panel(path,arm,seed,steps,cases,case_order):
    receipt=read(path.with_suffix('.receipt.json'));assert receipt['raw_sha256']==sha(path) and receipt['cases']==1536
    assert receipt['arm']==arm
    if seed:assert receipt['steps']==steps
    else:assert receipt['id']==f'{arm}-0-0' and steps==0
    panel=dict(arm=arm,seed=seed,steps=steps,success=np.empty(1536,dtype=bool),gates=np.empty(1536,dtype=np.int16),entered=np.empty(1536,dtype=np.int16),termination=np.empty(1536,dtype='U32'),values=np.empty((1536,len(METRICS))),goal_min=np.full((1536,9),np.nan))
    seen=set();flat=[];checks=Counter();legcounts=Counter()
    with path.open(encoding='utf8') as f:
        for i,line in enumerate(f):
            r=json.loads(line);cid=r['case'];assert i<1536 and cid==case_order[i] and cid not in seen;seen.add(cid);c=cases[cid]
            assert (r['arm'],r['seed'],r['steps'])==(arm,seed,steps)
            assert all(r[k]==c[k] for k in ['location','date','route','residual'])
            assert r['termination'] in ['success','timeout','operating_boundary','effort_exhaustion']
            complete=bool(r['complete']);legs=r['legs'];gates=int(r['gates']);assert complete==(gates==9)
            assert len(legs)==(9 if complete else gates+1) and sum(l['cause']=='success' for l in legs)==gates
            assert all(l['cause']=='success' for l in legs[:-1]) and legs[-1]['cause']==r['termination']
            elapsed=sum(l['elapsed_s'] for l in legs);effort=sum(l['effort'] for l in legs);path_m=sum(l['path_m'] for l in legs)
            assert near(elapsed,r['elapsed_s']) and near(effort,r['effort']) and near(path_m,r['path_m'])
            assert elapsed>0 and effort>=0 and path_m>=0 and effort<=911.355001 and math.isfinite(r['return_sum'])
            before=0.
            for j,l in enumerate(legs,1):
                assert l['leg']==j and near(l['start_s'],before) and 0<l['elapsed_s']<=135.0000001
                assert l['effort']>=0 and l['effort']<=1.05*l['elapsed_s']+1e-6 and l['path_m']>=0
                assert 0<=l['min_goal_m']<=l['final_goal_m']+1e-7 and 0<=l['cross_track_rms_m']<=l['cross_track_max_m']+1e-7
                if l['cause']=='success':assert l['min_goal_m']<=4.0000001
                panel['goal_min'][i,j-1]=l['min_goal_m'];before+=l['elapsed_s'];legcounts[j,l['cause']]+=1
            rms=math.sqrt(sum(l['elapsed_s']*l['cross_track_rms_m']**2 for l in legs)/elapsed);peak=max(l['cross_track_max_m'] for l in legs)
            assert near(rms,r['tracking_rms_m']) and near(peak,r['tracking_max_m'])
            ref=sum(math.dist(a,b) for a,b in zip(c['points'],c['points'][1:]))
            assert ref>0 and near(ref/1000,r['reference_route_km']);spent=effort*1000/ref
            assert near(spent,r['spent_effort_s_per_reference_km'])
            cost=r['completed_cost_effort_s_per_reference_km'];assert (cost is None and not complete) or (complete and near(cost,spent))
            assert near(max(0,911.25-effort),r['remaining_mission_effort_s'])
            captured=[l['min_goal_m'] for l in legs if l['cause']=='success']
            values=[path_m,effort,elapsed,rms,peak,average(captured),None if complete else legs[-1]['min_goal_m'],average([l['min_goal_m'] for l in legs]),spent,spent if complete else None,(path_m/ref-1)*100 if complete else None,max(0,911.25-effort)]
            assert all(v is None or math.isfinite(v) for v in values)
            panel['success'][i]=complete;panel['gates'][i]=gates;panel['entered'][i]=len(legs);panel['termination'][i]=r['termination'];panel['values'][i]=[np.nan if v is None else v for v in values]
            row=dict(case=cid,location=c['location'],date=c['date'],route=c['route'],residual=c['residual'],arm=arm,seed=seed,steps=steps,complete=int(complete),termination=r['termination'],captured_gates=gates,activated_gates=len(legs),unactivated_gates=9-len(legs),reference_route_m=ref)
            row.update(zip(METRICS,values));row.update({f'gate{j}_closest_sampled_m':float(panel['goal_min'][i,j-1]) if j<=len(legs) else None for j in range(1,10)});flat.append(row);checks['rows']+=1;checks['legs']+=len(legs)
    assert len(seen)==1536 and int(panel['success'].sum())==receipt['completed'] and int((~panel['success']).sum())==receipt['failures']
    csvwrite(f'cases/{arm}/{steps}/seed-{seed}.csv',flat)
    panel['receipt']=receipt;panel['checks']=checks;panel['legcounts']=legcounts
    return panel
def compare(left,right,label,seed,steps,kind):
    both=left['success']&right['success'];leftonly=left['success']&~right['success'];rightonly=~left['success']&right['success'];neither=~left['success']&~right['success']
    row=dict(comparison=label,kind=kind,seed=seed,steps=steps,left=left['arm'],right=right['arm'],left_steps=left['steps'],right_steps=right['steps'],cases=1536,left_completed=int(left['success'].sum()),right_completed=int(right['success'].sum()),both_complete=int(both.sum()),left_only=int(leftonly.sum()),right_only=int(rightonly.sum()),both_failed=int(neither.sum()),completion_change_pp=100*(int(right['success'].sum())-int(left['success'].sum()))/1536)
    diff=right['values'][both]-left['values'][both]
    for i,name in enumerate(METRICS):row[name+'_common_success_change'],row[name+'_common_success_n']=finite_stats(diff[:,i])
    return row
def main():
    start=time.monotonic();assert read(ROOT/'LOCAL-TRANSFER-VERIFICATION.json')['passed']
    (ROOT/'tables').mkdir(exist_ok=True);(ROOT/'cases').mkdir(exist_ok=True)
    frozen=ROOT/'ANALYSIS-FREEZE-v2.json';files={n:sha(ROOT/n) for n in ['ANALYSIS-PLAN.md','analyze_v2.py']}
    if frozen.exists():assert read(frozen)['files']==files
    else:save('ANALYSIS-FREEZE.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),post_completion_descriptive=True,files=files,packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','matplotlib']}))
    casefile=BASE/'development-cases.json';assert sha(casefile)=='52eb2818f5c4d804d932b5768c32675951f521b2b02845fe8093209a7d1cb724'
    case_list=read(casefile);cases={c['id']:c for c in case_list};order=list(cases);assert len(order)==1536 and all(c['scope']=='development' for c in case_list)
    panels={};sourceindex=[];seedrows=[];seedmetrics=[];failure_rows=[];gate_rows=[];checks=Counter()
    for arm in ARMS+GUIDES:
        for step in (STEPS if arm in ARMS else [0]):
            for seed in (SEEDS if arm in ARMS else [0]):
                path=SERVER/'evaluation'/f'{arm}-{seed}-{step}.jsonl' if arm in ARMS else STUDY/'guidance-reuse'/f'{arm}-0-0.jsonl'
                p=parse_panel(path,arm,seed,step,cases,order);panels[arm,seed,step]=p;checks.update(p['checks'])
                sourceindex.append(dict(arm=arm,seed=seed,steps=step,kind='new_learned' if seed else 'historical_fixed_guide',path=str(path),sha256=sha(path),receipt_sha256=sha(path.with_suffix('.receipt.json'))))
                completed=int(p['success'].sum());seedrows.append(dict(arm=arm,seed=seed,steps=step,cases=1536,completed=completed,failed=1536-completed,completion_pct=100*completed/1536,training_seeds=1 if seed else 0,first_gate_captured=int((p['gates']>=1).sum()),failed_first_gate=int((p['gates']==0).sum())))
                for status in ['all','completed','failed']:seedmetrics.append(dict(arm=arm,seed=seed,steps=step,status=status,cohort_missions=1536,cohort_completed=completed,cohort_failed=1536-completed,cohort_completion_pct=100*completed/1536,**summarize([p],[subset(p,status)])))
                for cause in ['success','timeout','operating_boundary','effort_exhaustion']:
                    mask=p['termination']==cause;remaining=p['values'][mask,MI['remaining_effort_s']]
                    failure_rows.append(dict(arm=arm,seed=seed,steps=step,cause=cause,n=int(mask.sum()),failed_with_positive_allowance=int((remaining>1e-7).sum()) if cause!='success' else 0,mean_remaining_effort_s=float(remaining.mean()) if len(remaining) else None))
            print(json.dumps(dict(stage='parsed',arm=arm,steps=step,panels=len(panels))),flush=True)
    summaries=[];overall=[];blocks=[];routes=[];case_rows=[];gates=[]
    for arm in ARMS+GUIDES:
        for step in (STEPS if arm in ARMS else [0]):
            group=[panels[arm,s,step] for s in (SEEDS if arm in ARMS else [0])];cohort=sum(int(p['success'].sum()) for p in group);total=1536*len(group)
            completion=[100*int(p['success'].sum())/1536 for p in group]
            summaries.append(dict(arm=arm,steps=step,training_seeds=30 if arm in ARMS else 0,policies=len(group),missions=total,completed=cohort,failed=total-cohort,mean_completion_pct=statistics.mean(completion),median_completion_pct=statistics.median(completion),worst_completion_pct=min(completion),best_completion_pct=max(completion),zero_success_policies=sum(v==0 for v in completion)))
            for status in ['all','completed','failed']:
                overall.append(dict(arm=arm,steps=step,status=status,training_seeds=30 if arm in ARMS else 0,cohort_missions=total,cohort_completed=cohort,cohort_failed=total-cohort,cohort_completion_pct=100*cohort/total,**summarize(group,[subset(p,status) for p in group])))
                for loc,date in sorted({(c['location'],c['date']) for c in case_list}):
                    base=np.array([c['location']==loc and c['date']==date for c in case_list]);blocks.append(dict(arm=arm,steps=step,status=status,location=loc,date=date,**cohort_counts(group,base),**summarize(group,[base&subset(p,status) for p in group])))
                for route in range(4):
                    base=np.array([c['route']==route for c in case_list]);routes.append(dict(arm=arm,steps=step,status=status,route=route,shares_training_turn_template=route==0,**cohort_counts(group,base),**summarize(group,[base&subset(p,status) for p in group])))
            for i,c in enumerate(case_list):
                mask=np.zeros(1536,dtype=bool);mask[i]=True
                case_rows.append(dict(arm=arm,steps=step,case=c['id'],location=c['location'],date=c['date'],route=c['route'],residual=c['residual'],**summarize(group,[mask for _ in group])))
            for gate in range(1,10):
                entered=sum(int((p['entered']>=gate).sum()) for p in group);captured=sum(int((p['gates']>=gate).sum()) for p in group)
                gates.append(dict(arm=arm,steps=step,gate=gate,all_attempts=total,entered=entered,captured=captured,unconditional_capture_pct=100*captured/total,conditional_capture_given_entry_pct=100*captured/entered if entered else None))
    comparisons=[]
    for seed in SEEDS:
        for step in STEPS:comparisons.append(compare(panels['narrow',seed,step],panels['broad',seed,step],'broad_minus_narrow',seed,step,'reset_width'))
        for arm in ARMS:
            comparisons.append(compare(panels[arm,seed,500000],panels[arm,seed,1000000],arm+'_1M_minus_500k',seed,0,'budget'))
            for step in STEPS:
                for guide in GUIDES:comparisons.append(compare(panels[guide,0,0],panels[arm,seed,step],arm+'_minus_'+guide,seed,step,'guidance'))
    pairsummary=[]
    for label,step in sorted({(x['comparison'],x['steps']) for x in comparisons}):
        group=[x for x in comparisons if x['comparison']==label and x['steps']==step];changes=[x['completion_change_pp'] for x in group]
        row=dict(comparison=label,steps=step,learned_seed_pairs=len(group),mean_completion_change_pp=statistics.mean(changes),median_completion_change_pp=statistics.median(changes),worst_completion_change_pp=min(changes),best_completion_change_pp=max(changes),improved=sum(v>0 for v in changes),worsened=sum(v<0 for v in changes),tied=sum(v==0 for v in changes),**{k:sum(x[k] for x in group) for k in ['cases','left_completed','right_completed','both_complete','left_only','right_only','both_failed']})
        for name in METRICS:
            good=[x for x in group if x[name+'_common_success_n']>0];n=sum(x[name+'_common_success_n'] for x in good)
            row[name+'_common_success_pooled_change']=sum(x[name+'_common_success_change']*x[name+'_common_success_n'] for x in good)/n if n else None;row[name+'_common_success_n']=n;row[name+'_common_success_equal_seed_change']=average([x[name+'_common_success_change'] for x in good]);row[name+'_contributing_seed_pairs']=len(good)
        pairsummary.append(row)
    historical=[]
    hist=STUDY.parent/'efficiency-evaluation-20261130/shared-budget-stress-side-v1/completion-audit-20261130-1136/per-policy-comparison.csv'
    with hist.open(newline='',encoding='utf8') as f:
        for old in csv.DictReader(f):
            if old['arm'] not in ['rest','uniform']:continue
            arm={'rest':'narrow','uniform':'broad'}[old['arm']];seed=int(old['seed']);step=int(old['steps']);p=panels[arm,seed,step]
            new=int(p['success'].sum());historical.append(dict(arm=arm,seed=seed,steps=step,E37_frozen_policy_completed=int(old['shared_completed']),E38_matched_training_completed=new,descriptive_change_pp=100*(new-int(old['shared_completed']))/1536,comparison_scope='Preparation bundle changes; not isolated budget/input causality'))
    outputs={'source-index.csv':sourceindex,'per-seed-completion.csv':seedrows,'per-seed-metrics.csv':seedmetrics,'completion-summary.csv':summaries,'overall-by-status.csv':overall,'per-site-date.csv':blocks,'per-route.csv':routes,'per-development-case.csv':case_rows,'gate-capture.csv':gates,'failure-types.csv':failure_rows,'paired-comparisons-per-seed.csv':comparisons,'paired-comparison-summary.csv':pairsummary,'historical-E37-context.csv':historical}
    for name,rows in outputs.items():csvwrite('tables/'+name,rows)
    learned=[x for x in seedrows if x['seed']];assert len(learned)==120 and sum(x['cases'] for x in learned)==184320
    failed=sum(x['failed'] for x in learned);terminated=Counter()
    for p in panels.values():
        if p['seed']:terminated.update(p['termination'].tolist())
    result=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),counts=dict(learners=60,learned_panels=120,learned_attempts=184320,learned_completed=sum(x['completed'] for x in learned),learned_failed=failed,reused_guidance_attempts=3072,total_activated_legs=checks['legs']),completion=summaries,paired=pairsummary,learned_termination_counts=dict(terminated),source_checks=dict(checks),intervals_reported=False,all_failures_retained=True,final_test_access=False,new_rollouts=False,elapsed_s=time.monotonic()-start)
    save('SUMMARY.json',result)
    save('ANALYSIS-OUTPUT-HASHES.json',dict(at=result['at'],files={p.relative_to(ROOT).as_posix():sha(p) for folder in ['tables','cases'] for p in (ROOT/folder).rglob('*.csv')}))
    print(json.dumps(dict(done=True,counts=result['counts'],completion=summaries,elapsed_s=result['elapsed_s'])),flush=True)
if __name__=='__main__':main()
