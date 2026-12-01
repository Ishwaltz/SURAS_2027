"""Frozen descriptive analysis; all outcomes retained, no selection or confirmatory tests."""
import os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'runtime-cache/matplotlib')
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from width_common import *
import csv,math,collections,time
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from calibrate_intervals import stats,weights

def write_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)

def main():
    tick=time.perf_counter();p=plan()
    if not read(EXT/'verification/quantitative-verification.json')['passed']:raise ValueError('Unverified quantitative data')
    if not read(EXT/'verification/media-verification.json')['passed']:raise ValueError('Replay verification not complete')
    verified_files=read(EXT/'verification/FILES.json')['files']
    out=EXT/'results';out.mkdir(exist_ok=False);plots=out/'plots';plots.mkdir()
    cases=read(BASE/'development-cases.json');byid={c['id']:c for c in cases}
    block_order=sorted({(c['location'],c['date']) for c in cases},key=lambda x:(x[1][:7],x[0],x[1]));block_index={x:i for i,x in enumerate(block_order)}
    arms=['rest','width045','width090','width135','uniform','heading'];steps=[500000,1000000]
    tensors={};captured={};entered={};causes={};seed_rows=[];input_hashes={}
    for arm in arms:
        for step in steps:
            key=f'{arm}-{step}';z=np.zeros((30,192));cn=np.zeros((12,30,192));en=np.zeros_like(cn);counts=collections.Counter()
            for seed in p['seeds']:
                root=EXT/'evaluation' if arm.startswith('width') else E34/'evaluation' if arm=='uniform' else BASE/'evaluation/variance'
                path=root/f'{arm}-{seed}-{step}.jsonl';receipt=path.with_suffix('.receipt.json');rec=read(receipt)
                for artifact in (path,receipt):
                    if arm.startswith('width'):expected=verified_files[artifact.relative_to(EXT).as_posix()]
                    else:
                        origin=E34 if arm=='uniform' else BASE;scope='E34' if arm=='uniform' else 'BASE'
                        expected=p['endpoint_files'][scope+'/'+artifact.relative_to(origin).as_posix()]
                    if sha(artifact)!=expected:raise ValueError('Input changed since frozen/verified identity')
                if sha(path)!=rec['payload_sha256']:raise ValueError('Changed raw outcomes')
                input_hashes[str(path)]=rec['payload_sha256'];input_hashes[str(receipt)]=sha(receipt)
                seen=set();seed_causes=collections.Counter();good=0;si=seed-71001
                for line in path.read_text().splitlines():
                    row=json.loads(line);cid=row['case'];c=byid[cid]
                    if cid in seen or (row['arm'],row['seed'],row['steps'])!=(arm,seed,step):raise ValueError('Row identity mismatch')
                    seen.add(cid);j=block_index[(c['location'],c['date'])];z[si,j]+=int(row['complete'])/8
                    good+=int(row['complete']);counts[row['termination']]+=1;seed_causes[row['termination']]+=1
                    for k,leg in enumerate(row['legs']):
                        if k==0:east,north=c['points'][0];heading=c['heading'];activation=0.
                        else:
                            previous=row['legs'][k-1]
                            if previous['cause']!='success':raise ValueError('Activation after failed leg')
                            state=previous['end_state'];activation=state[0];east,north,heading=state[5:8]
                        if abs(leg['start_s']-activation)>1e-7:raise ValueError('Activation timing mismatch')
                        goal=c['points'][k+1];bearing=math.atan2(goal[0]-east,goal[1]-north)
                        error=(heading-bearing+math.pi)%(2*math.pi)-math.pi
                        bin_index=min(11,int(abs(math.degrees(error))//15));en[bin_index,si,j]+=1;cn[bin_index,si,j]+=leg['cause']=='success'
                if seen!=set(byid) or good!=rec['complete']:raise ValueError('Panel mismatch')
                seed_rows.append(dict(arm=arm,seed=seed,steps=step,completed=good,cases=1536,completion_pct=good/1536*100,termination_counts=json.dumps(dict(seed_causes),sort_keys=True)))
            tensors[key]=z;captured[key]=cn;entered[key]=en;causes[key]=dict(counts)
    calibration=read(EXT/'calibration-attempt-1/RESULT.json');families={r['family']:r for r in calibration['families']}
    rng=np.random.default_rng(202611261340);s,b=weights(rng,20000)
    np.savez_compressed(out/'crossed-bootstrap-weights.npz',seed_counts=np.rint(s*30).astype(np.uint8),site_date_counts=np.rint(b*192).astype(np.uint8))
    ps=np.full((1,30),1/30);pb=np.full((1,192),1/192)
    interval_rows=[];bootstrap_values={}
    def interval(name,family,item):
        m,se,ok=stats(item,ps,pb);mean=float(m[0]) if np.isfinite(m[0]) else None
        result=dict(name=name,family=family,estimate=mean,SE=float(se[0]) if np.isfinite(se[0]) else None,low=None,high=None,
            method='empirically calibrated pointwise studentized conditional product-bootstrap; old-data calibration does not validate future crossed-block design')
        if not families[family]['passed']:result['interval_status']='family_failed_existing_data_validation'
        elif not ok[0] or not np.isfinite(se[0]) or se[0]==0:result['interval_status']='undefined_or_zero_observed_SE'
        elif item['kind']=='ratio' and (item['denominator'].sum()<30 or np.count_nonzero(item['denominator'].sum(1))<10):result['interval_status']='sparse'
        else:
            parts=[stats(item,s[start:start+200],b[start:start+200]) for start in range(0,20000,200)]
            bm,bs,bok=[np.concatenate([part[j] for part in parts]) for j in range(3)]
            bootstrap_values[name]=bm
            if not bok.all() or not np.isfinite(bm).all() or not np.isfinite(bs).all():result['interval_status']='undefined_bootstrap_draw'
            else:
                q=families[family]['critical'];limits=(-1.,1.) if family==1 else (0.,1.)
                result.update(low=float(np.clip(m[0]-q*se[0],*limits)),high=float(np.clip(m[0]+q*se[0],*limits)),critical=q,
                    interval_status='old_data_calibrated_model_conditional_transfer_unvalidated',bootstrap_replicates=20000,
                    bootstrap_SD=float(np.std(bm,ddof=1)),MC_to_exact_variance_ratio=float(np.var(bm,ddof=1)/(se[0]**2)))
        interval_rows.append(result);return result
    means={}
    for key in sorted(tensors):means[key]=interval(key,0,dict(kind='linear',numerator=tensors[key]))
    changes=[];change_summaries=[]
    for arm in arms:
        difference=tensors[f'{arm}-1000000']-tensors[f'{arm}-500000']
        result=interval(f'{arm}-1000000-minus-500000',1,dict(kind='linear',numerator=difference))
        values=difference.mean(1)*100
        for seed,value in zip(p['seeds'],values):changes.append(dict(arm=arm,seed=seed,change_pp=float(value)))
        change_summaries.append(dict(arm=arm,mean_change_pp=float(values.mean()),improved=int(np.sum(values>1e-12)),worsened=int(np.sum(values<-1e-12)),tied=int(np.sum(np.abs(values)<=1e-12)),interval=result))
    contrast_rows=[]
    pairs=[('width045','rest'),('width090','width045'),('width135','width090'),('uniform','width135')]
    pairs+=[(a,'uniform') for a in ('width045','width090','width135')]+[(a,'heading') for a in ('width045','width090','width135')]
    for step in steps:
        for a,ref in pairs:
            contrast_rows.append(interval(f'{a}-minus-{ref}-{step}',1,dict(kind='linear',numerator=tensors[f'{a}-{step}']-tensors[f'{ref}-{step}'])))
    curves=[]
    for key in sorted(tensors):
        for k in range(12):
            n=captured[key][k];d=entered[key][k];entries=int(d.sum());success=int(n.sum());support=int(np.count_nonzero(d.sum(1)))
            result=interval(f'{key}-bin{k*15:03d}-{(k+1)*15:03d}',2,dict(kind='ratio',numerator=n,denominator=d))
            curves.append(dict(arm=key.rsplit('-',1)[0],steps=int(key.rsplit('-',1)[1]),bin_low_deg=k*15,bin_high_deg=(k+1)*15,entered=entries,captured=success,contributing_seeds=support,
                probability=success/entries if entries else None,low=result['low'],high=result['high'],interval_status=result['interval_status'],sparse=entries<30 or support<10,
                scope='All activated legs including initial leg; conditional on activation; policy-dependent survivor selection'))
    worst=[]
    for arm in arms:
        for step in steps:
            values=tensors[f'{arm}-{step}'].mean(1)*100;idx=int(np.argmin(values))
            worst.append(dict(arm=arm,steps=step,worst_seed=p['seeds'][idx],worst_completion_pct=float(values[idx]),mean_completion_pct=float(values.mean()),best_completion_pct=float(values.max()),seed_SD_pp=float(values.std(ddof=1)),failure_counts=json.dumps(causes[f'{arm}-{step}'],sort_keys=True)))
    write_csv(out/'per-seed-results.csv',seed_rows);write_csv(out/'paired-budget-per-seed.csv',changes);write_csv(out/'worst-seed-and-failure-types.csv',worst)
    write_csv(out/'conditional-capture-by-heading-bin.csv',curves);write_csv(out/'intervals.csv',interval_rows)
    np.savez_compressed(out/'bootstrap-statistics.npz',**bootstrap_values)
    arrays={}
    for key in tensors:arrays[key+'_completion']=tensors[key];arrays[key+'_captured']=captured[key];arrays[key+'_entered']=entered[key]
    np.savez_compressed(out/'analysis-tensors.npz',**arrays)
    # Reread saved artifacts; fail before figures/report if any denominator or count differs.
    with np.load(out/'analysis-tensors.npz') as saved:
        for name,array in arrays.items():
            if not np.array_equal(saved[name],array):raise ValueError('Saved tensor differs')
    reread=list(csv.DictReader((out/'per-seed-results.csv').open(encoding='utf8',newline='')))
    if len(reread)!=360:raise ValueError('Per-seed CSV row count')
    for row in reread:
        key=f"{row['arm']}-{row['steps']}";si=int(row['seed'])-71001
        if int(row['completed'])!=round(float(tensors[key][si].sum())*8):raise ValueError('Raw/tensor/CSV completion differs')
    for row in csv.DictReader((out/'conditional-capture-by-heading-bin.csv').open(encoding='utf8',newline='')):
        key=f"{row['arm']}-{row['steps']}";k=int(row['bin_low_deg'])//15
        if int(row['entered'])!=int(entered[key][k].sum()) or int(row['captured'])!=int(captured[key][k].sum()):raise ValueError('Gate CSV/tensor count differs')
    for row in csv.DictReader((out/'paired-budget-per-seed.csv').open(encoding='utf8',newline='')):
        arm=row['arm'];si=int(row['seed'])-71001
        expected=float((tensors[f'{arm}-1000000'][si]-tensors[f'{arm}-500000'][si]).mean())*100
        if abs(float(row['change_pp'])-expected)>1e-10:raise ValueError('Paired-change CSV differs')
    for key,z in tensors.items():
        if sum(causes[key].values())!=46080 or round(float(z.sum())*8)!=causes[key].get('success',0):raise ValueError('Failure/success arithmetic differs')
    save(out/'raw-tensor-csv-reconciliation.json',dict(at=now(),passed=True,per_seed_rows=360,gate_bins=144,paired_changes=180,raw_outcomes=552960))
    ordered=arms[:5];xs=[math.degrees(.5),45,90,135,180]
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,step in zip(axes,steps):
        yy=[]
        for arm,x in zip(ordered,xs):
            values=tensors[f'{arm}-{step}'].mean(1)*100;mu=means[f'{arm}-{step}'];yy.append(float(values.mean()))
            ax.scatter(x+np.linspace(-1.4,1.4,30),values,s=17,alpha=.7,color='#22798c')
            ax.plot(x,values.mean(),'D',color='#a63726')
            if mu['low'] is not None:ax.vlines(x,mu['low']*100,mu['high']*100,color='#a63726',lw=2)
        ax.plot(xs,yy,color='#22798c',lw=1,alpha=.7)
        ax.axhline(tensors[f'heading-{step}'].mean()*100,color='#916092',ls='--',label='Donor mean (separate reference)')
        ax.set(title=f'{step//1000}k decisions | every policy seed shown',xlabel='Uniform reset-heading half-width W (degrees)',xticks=xs,xticklabels=['28.65','45','90','135','180'],ylim=(-2,102));ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('9-gate development-route completion (%)')
    fig.suptitle('Descriptive dose-response; lines connect observed means, not a fitted monotonic model\nIntervals, where present: old-data calibrated, model conditional; future design coverage unvalidated',fontsize=10)
    fig.tight_layout();fig.savefig(plots/'01-completion-vs-width-every-seed.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for ax,step in zip(axes,steps):
        for arm in arms:
            rr=[r for r in curves if r['arm']==arm and r['steps']==step];x=np.arange(7.5,180,15);y=np.array([r['probability'] if r['probability'] is not None else np.nan for r in rr])
            line=ax.plot(x,y,marker='.',label=arm,lw=1)[0]
            low=np.array([r['low'] if r['low'] is not None else np.nan for r in rr]);high=np.array([r['high'] if r['high'] is not None else np.nan for r in rr])
            ax.fill_between(x,low,high,alpha=.08,color=line.get_color())
            for xx,r in zip(x,rr):
                if r['sparse'] and r['probability'] is not None:ax.scatter(xx,r['probability'],color='grey',s=35,zorder=5)
        ax.set(title=f'{step//1000}k | all activated legs, including initial leg',xlabel='Absolute actual heading error at goal activation (degrees)',ylim=(-.02,1.02));ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_ylabel('Capture probability GIVEN gate activation')
    fig.suptitle('Policy-dependent risk sets: later failures remove later entries; this is not a causal angle effect\nCounts and contributing seeds are in conditional-capture-by-heading-bin.csv; failed interval families have no bands',fontsize=10)
    fig.tight_layout();fig.savefig(plots/'02-conditional-capture-by-entry-heading.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5))
    for j,arm in enumerate(arms):
        vals=np.array([r['change_pp'] for r in changes if r['arm']==arm]);ax.scatter(j+np.linspace(-.12,.12,30),vals,s=20,alpha=.75)
        ax.plot(j,vals.mean(),'D',color='black')
    ax.axhline(0,color='grey',lw=1);ax.set(xticks=range(6),xticklabels=arms,ylabel='1M minus500k completion (percentage points)',title='Same learner, same development cases: every seed change retained');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(plots/'03-paired-budget-change-every-seed.png',dpi=180);plt.close(fig)
    summary=dict(at=now(),status='completed_descriptive_development_analysis',means=means,worst_seed=worst,budget_changes=change_summaries,contrasts=contrast_rows,
        interval_calibration=[dict(family=r['name'],passed=r['passed'],critical=r['critical']) for r in calibration['families']],
        limitations=['No NI, equivalence, sufficient-width, plateau or field reliability claim.','Existing-data calibration does not validate future crossed-block design.','Fixed SAC, HPG, reduced vehicle, ideal observations and teacher-conditioned contexts.','192 site-date blocks and1536 cases are fixed development support, not independent ocean replications.','Gate curves are conditional on activation and policy-dependent survival.'],
        final_test_accessed=False,new_cases=0,analysis_wall_s=time.perf_counter()-tick)
    save(out/'summary.json',summary);save(out/'INPUT-HASHES.json',input_hashes)
    lines=['# E35: reset-heading width and SAC development-route completion','',f'Generated {now()}. Author: Khushi Mhamane.','',
        'All90 new learners and180 complete evaluation panels were verified before analysis. Rest and uniform endpoints are reused; donor headings are a separate reference. Every seed and failure is retained.','',
        '|Arm|500k completion|1M completion|Worst1M seed|','|---|---:|---:|---:|']
    for arm in arms:
        w=next(r for r in worst if r['arm']==arm and r['steps']==1000000)
        lines.append(f"|{arm}|{means[f'{arm}-500000']['estimate']*100:.2f}%|{means[f'{arm}-1000000']['estimate']*100:.2f}%|{w['worst_seed']}: {w['worst_completion_pct']:.2f}%|")
    lines+=['','The observed dose-response is reported without imposing monotonicity. A curve that is flat, irregular or worse at larger widths is retained as observed. No threshold or plateau is inferred.','',
        'The contribution is a controlled descriptive sensitivity study of reset angular support within one fixed SAC recipe and teacher-conditioned simulator context. It introduces no new algorithm and establishes neither a sufficient width nor operational superiority over conventional guidance.','',
        'The guidance envelope is167.57degrees. Only180degrees lies beyond it, so sufficiency and a beyond-envelope plateau are not tested. Guidance entry angles are a reference distribution, not a hard support requirement.','',
        'Intervals use only passing families from the single prior calibration attempt. Validation is conditional on resampled existing data and does not validate the future crossed-block design. The95% target was checked against a94% acceptance floor; coverage can be conservative. Pointwise intervals do not provide simultaneous ranking.','',
        'Naive one-sided nominal2.5% seed-only false-NI rates in Phase2 were about7.0%,5.85%,5.1%,4.19% for N10,15,20,30 under the declared zero-correlation empirical model. E35 makes no NI inference.','',
        'See per-seed-results.csv, paired-budget-per-seed.csv, worst-seed-and-failure-types.csv and conditional-capture-by-heading-bin.csv for the complete denominators and individual outcomes. Videos cycle four preselected cases;100k/250k are illustrations only.','',
        '## Protocol deviations','', 'No automated scientific deviations are permitted. Operational failures, recovery attempts and any manual deviations must be read alongside queue-journal.jsonl, failure.json (if present), per-run events and DEVIATIONS.json. This report does not certify that an unreviewed journal contains no deviation.']
    (EXT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    old_schema=read(EXT/'dashboard-schema-reference.json')
    record={k:old_schema[k] for k in ('category','priority','priority_reason','reproduction_note')}
    record.update(id='E35',name='Reset-heading width dose-response',aim='Describe route completion as uniform goal-relative heading reset support widens.',
        question='How does uniform goal-relative reset-heading half-width affect SAC9-gate development-route completion at matched budgets?',
        description='Three new widths45/90/135degrees,30matched seeds each; existing0.5rad/180degree endpoints reused;500k and1M full-panel development evaluation.',
        status='DRAFT: verified outputs; independent scientific review pending',rating='Non-conclusive',rating_scope='Descriptive finite-development dose-response; no sufficiency, plateau, NI or field conclusion.',
        finding='; '.join(f"{a}: {means[f'{a}-1000000']['estimate']*100:.2f}% mean1M completion" for a in arms),
        specification=p,positives=['Matched seed labels and exact cases; all seeds, failures and both budgets retained.','Protocol and single-attempt interval-calibration rule hashed before training.'],
        limitations=summary['limitations'],contribution='Controlled descriptive reset-support sensitivity within a fixed HPG/SAC simulator recipe; remaining novelty is modest.',
        distribution=dict(varies=['Reset-heading width, training seed and registered development cases.'],fixed=['SAC configuration, HPG currents, zero initial water-relative motion/actuators and teacher-derived bank contexts.'],paired='Same1536cases and matched seed labels; same learner at500k/1M.',limit='Development-only finite support; final test untouched.'),
        media=[dict(path='results/plots/'+f.name,title=f.stem,interpretation='Descriptive verified development data; no threshold or field claim.') for f in sorted(plots.glob('*.png'))],
        sources=['PROTOCOL.md','PROTOCOL-FREEZE.json','verification/quantitative-verification.json','calibration-attempt-1/RESULT.json','results/summary.json'],deviations='DEVIATIONS.json and operational journals require human/AI review before importing this DRAFT record.')
    save(EXT/'DRAFT-E35.json',record)
    files={f.relative_to(EXT).as_posix():sha(f) for f in [*(out.rglob('*')),EXT/'results.md',EXT/'DRAFT-E35.json'] if f.is_file()}
    save(out/'MANIFEST.json',dict(at=now(),files=files))

if __name__=='__main__':main()
