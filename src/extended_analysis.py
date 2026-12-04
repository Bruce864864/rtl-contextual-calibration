"""Independent offline recomputation adapted from the research handoff.

Outputs use the original per-stage summary schemas. The statistical code
operates on exact stored predictions and makes no network calls.
"""
import csv
import json
import platform
from itertools import combinations

import numpy as np
import scipy
import sklearn
from scipy.special import expit

from calibration import (analyze, calibrate, classification_metrics, pair_indices, selective, tie_keys,
                         cost_sensitive, prior_shift, disagreement, PROMPTS, METHODS, COVERAGE,
                         PRIOR_GRID, FN_COSTS, REVIEW_COSTS, reliability_bins, log_odds_of_mean)
from report_analysis import load_inputs


def reproduce(output):
    output.mkdir(parents=True, exist_ok=True)
    def write_csv(name, rows):
        rows=list(rows)
        with (output / name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

    def clean(x):
        if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [clean(v) for v in x]
        if isinstance(x,np.generic): return clean(x.item())
        if isinstance(x,float) and not np.isfinite(x): return None
        return x

    def dump(name,x): (output / name).write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n',encoding='utf-8')

    protocol, supervised, refs, _, y, pairs, families, scores, cases, _, _ = load_inputs()
    y = y.astype(int)
    prior_setting = protocol["prior_m3"]
    methods=calibrate(scores,refs,supervised,prior=prior_setting); slots=pair_indices(pairs,y); keys=tie_keys(cases)
    secondary=analyze(y,cases,pairs,scores,refs,supervised,secondary=True)
    dump('frozen_secondary_points.json',secondary)
    metrics=[]; macro=[]; cost=[]; risk=[]; curves=[]; bins=[]; prior=[]; cmp=[]; threshold=[]
    for m,s in methods.items():
        rows=[]
        for j,p in enumerate(PROMPTS):
            v=classification_metrics(y,s[:,j],slots); rows.append(v); metrics.append(dict(method=m,prompt=p,n=len(y),**v))
            sel=selective(y,s[:,j],keys)
            risk.extend(dict(method=m,prompt=p,target_coverage=c,aurc=sel['aurc'],**d) for c,d in sel['coverage_grid'].items())
            curves.extend(dict(method=m,prompt=p,retained=i+1,coverage=float(c),risk=float(vv)) for i,(c,vv) in enumerate(zip(sel['coverage_curve'],sel['risk_curve'])))
            bins.extend(dict(method=m,prompt=p,**v) for v in reliability_bins(y,s[:,j]))
            for fn in FN_COSTS:
                for rev in REVIEW_COSTS: cost.append(dict(method=m,prompt=p,fn_cost=fn,fp_cost=1,review_cost=rev,**cost_sensitive(y,s[:,j],fn,rev)))
        macro.append(dict(method=m,n_cells=len(y)*4,**{k:sum(x[k] for x in rows) if k in ['tp','tn','fp','fn'] else float(np.mean([x[k] for x in rows])) for k in rows[0]},disagreement=disagreement(s),fixed=int(((s>0)==y[:,None]).__and__((scores>0)!=y[:,None]).sum()),added=int(((s>0)!=y[:,None]).__and__((scores>0)==y[:,None]).sum())))
        for i,j in combinations(range(4),2): cmp.append(dict(method=m,prompt_a=PROMPTS[i],prompt_b=PROMPTS[j],n=len(y),disagreement_count=int(((s[:,i]>0)!=(s[:,j]>0)).sum()),mean_score_difference=float((s[:,i]-s[:,j]).mean())))
    for j,p in enumerate(PROMPTS):
        t=float(log_odds_of_mean(refs[:,j])); between=(scores[:,j]>0)&(scores[:,j]<=t)
        threshold.append(dict(prompt=p,cc_log_odds_cutoff=t,cc_raw_probability_cutoff=float(expit(t)),correct_between=int((between&(y==0)).sum()),buggy_between=int((between&(y==1)).sum()),buggy_above_cc=int(((scores[:,j]>t)&(y==1)).sum()),buggy_at_or_below_raw=int(((scores[:,j]<=0)&(y==1)).sum())))
    for pi in PRIOR_GRID:
        for j,p in enumerate(PROMPTS):
            t=prior_shift(scores[:,j],pi); v=classification_metrics(y,scores[:,j]-t,slots);prior.append(dict(prior=pi,prompt=p,tau=t,**v))
    for name,rows in [('per_prompt_metrics.csv',metrics),('macro_metrics.csv',macro),('cost_grid_per_prompt.csv',cost),('selective_grid_per_prompt.csv',risk),('risk_coverage_full_curves.csv',curves),('reliability_bins.csv',bins),('prior_sensitivity_per_prompt.csv',prior),('prompt_pair_disagreement.csv',cmp),('cc_threshold_diagnostics.csv',threshold)]: write_csv(name,rows)
    write_csv('cost_grid_macro.csv',[dict(method=m,fn_cost=fn,fp_cost=1,review_cost=rev,mean_cost=np.mean([v['mean_cost'] for v in group]),**{k:sum(v[k] for v in group) for k in ('refer','flag','accept','false_accept','false_reject')}) for m in METHODS for fn in FN_COSTS for rev in REVIEW_COSTS for group in [[v for v in cost if v['method']==m and v['fn_cost']==fn and v['review_cost']==rev]]])
    write_csv('selective_grid_macro.csv',[dict(method=m,target_coverage=c,actual_coverage=np.mean([v['coverage'] for v in group]),retained=sum(v['retained'] for v in group),risk=np.mean([v['risk'] for v in group]),false_accept=sum(v['missed_bugs'] for v in group),false_reject=sum(round(v['risk']*v['retained'])-v['missed_bugs'] for v in group),aurc=np.mean([v['aurc'] for v in group]),referred_buggy=sum(v['referred_buggy'] for v in group),referred_correct=sum(v['referred_correct'] for v in group)) for m in METHODS for c in COVERAGE for group in [[v for v in risk if v['method']==m and v['target_coverage']==c]]])
    # Weighted whole-family resampling is equivalent to explicitly repeating each family's rows.
    # Each family is balanced because complete siblings remain together. Thus BA == accuracy.
    unique,inv=np.unique(families,return_inverse=True); k=len(unique); n=protocol["bootstrap"]["replicates"]
    rng=np.random.default_rng(protocol["bootstrap"]["seed"]); draws=rng.integers(0,k,size=(n,k)); counts=np.stack([(draws==j).sum(axis=1) for j in range(k)],axis=1)
    columns=['accuracy_delta','brier_delta','nll_delta','disagreement_reduction']; rows=[]
    point={m:np.array([next(x['accuracy'] for x in macro if x['method']==m)-macro[0]['accuracy'],next(x['brier'] for x in macro if x['method']==m)-macro[0]['brier'],next(x['nll'] for x in macro if x['method']==m)-macro[0]['nll'],macro[0]['disagreement']-disagreement(methods[m])]) for m in METHODS}
    all_results={m:[] for m in METHODS}
    for start in range(0,n,256):
        w=counts[start:start+256,inv]; den=w.sum(axis=1)[:,None]; raw=scores[None,:,:]; truth=y[None,:,None]
        # average across cases with multiplicity, then across prompts
        def stat(s):
            pred=s>0
            acc=np.sum(w[:,:,None]*(pred==truth),axis=1)/den
            b=np.sum(w[:,:,None]*(expit(s)-truth)**2,axis=1)/den
            ll=np.sum(w[:,:,None]*np.logaddexp(0,np.where(truth,-s,s)),axis=1)/den
            dis=np.mean(np.stack([np.sum(w*(pred[:,:,i]!=pred[:,:,j]),axis=1)/den[:,0] for i,j in combinations(range(4),2)],axis=1),axis=1)
            return np.column_stack((acc.mean(1),b.mean(1),ll.mean(1),-dis))
        base=stat(raw)
        batch_tau=np.log((w@expit(scores))/(w@expit(-scores)))
        # weighted root, same target mean probability .5 as frozen brentq solver
        lo=np.full((len(w),4),float(scores.min()-40)); hi=np.full_like(lo,float(scores.max()+40))
        for _ in range(60):
            mid=(lo+hi)/2; v=(w[:,:,None]*expit(raw-mid[:,None,:])).sum(axis=1)/den
            lo=np.where(v>prior_setting,mid,lo); hi=np.where(v>prior_setting,hi,mid)
        tau=(lo+hi)/2
        for m in METHODS:
            s=(raw-batch_tau[:,None,:] if m=='M2' else raw-tau[:,None,:] if m=='M3' else methods[m][None,:,:])
            all_results[m].append(stat(s)-base)
    summary=[]; drawcols={'replicate':np.arange(1,n+1)}
    for m in METHODS:
        a=np.concatenate(all_results[m],axis=0)
        for j,metric in enumerate(columns):
            ci=np.quantile(a[:,j],[.025,.975]); summary.append(dict(method=m,metric=metric,point=float(point[m][j]),ci_low=float(ci[0]),ci_high=float(ci[1]),valid_resamples=n)); drawcols[f'{m}.{metric}']=a[:,j]
    write_csv('bootstrap_summary.csv',summary)
    write_csv('bootstrap_draws.csv',({k:float(v[i]) if k!='replicate' else int(v[i]) for k,v in drawcols.items()} for i in range(n)))
    write_csv('bootstrap_family_multiplicities.csv',({'replicate':i+1,**{str(f):int(counts[i,j]) for j,f in enumerate(unique)}} for i in range(n)))
    dump('analysis_metadata.json',{'source':'data/processed/final_test_scores.csv','n_cases':len(y),'families':k,'n_draws':n,'seed':protocol['bootstrap']['seed'],'bootstrap':'Whole-family weighted re-sampling, equivalent to duplicating rows; M2/M3 refitted using weighted target scores, M1/M4/M5 fixed. M3 solved by 60 bisection steps (same objective as frozen brentq). All comparisons pointwise; no multiplicity correction.','accuracy_note':'Accuracy equals BA in balanced complete-pair resamples.','python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__})
    print('Recomputed',len(metrics),'method-prompt metric rows;',len(cost),'cost grid rows;',n,'bootstrap replicates')
    print([x for x in summary if x['method']=='M1'])
