"""Recompute review evidence from immutable per-image inference outputs."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pr26_adaptation import fit_target_profile, save_profile, evaluate_profile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent

def read(path):
    return json.loads((BASE / path).read_text())

def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return [float(center-radius), float(center+radius)]

def metrics(y, decisions):
    decided = decisions >= 0
    correct = decisions == y
    real, fake = y == 0, y == 1
    fp = int(np.sum(real & (decisions == 1)))
    tp = int(np.sum(fake & (decisions == 1)))
    return dict(n=len(y), correct=int(correct.sum()), coverage=float(decided.mean()),
                accuracy_all=float(correct.mean()),
                accuracy_decided=float(correct[decided].mean()) if decided.any() else None,
                selective_risk=float(1-correct[decided].mean()) if decided.any() else None,
                tpr=tp/int(fake.sum()), fpr=fp/int(real.sum()),
                tp=tp, fp=fp, n_real=int(real.sum()), n_fake=int(fake.sum()),
                fpr_wilson95=wilson(fp,int(real.sum())), tpr_wilson95=wilson(tp,int(fake.sum())),
                accuracy_wilson95=wilson(int(correct.sum()),len(y)))

def decisions(rows, key):
    mapping = {'ai':1, 'real':0, 'abstain':-1}
    return np.array([mapping.get((row.get(key) or {}).get('decision'),-1) for row in rows])

def paired(y, candidate, baseline, seed):
    rng = np.random.default_rng(seed)
    delta = (candidate == y).astype(float) - (baseline == y).astype(float)
    values=[]
    for _ in range(5000):
        indices=np.concatenate([rng.choice(np.flatnonzero(y==label),int(np.sum(y==label))) for label in [0,1]])
        values.append(float(delta[indices].mean()))
    return dict(accuracy_delta=float(delta.mean()),ci95=np.quantile(values,[.025,.975]).tolist(),seed=seed,replicates=5000)

dev=read('mirage/dev.json')
dev_y=np.array([row['label'] for row in dev])
dev_scores={name:np.array([row['normalized']['branch_scores'][key] for row in dev]) for name,key in [('legacy_fusion','legacy'),('modern_clip','modern')]}
profiles={}
for budget in [.01,.05,.10]:
    profile=fit_target_profile('mirage-pilot',dev_scores,dev_y,target_fpr=budget)
    profiles[budget]=profile
    save_profile(HERE/f'profile_{int(budget*100)}pct.json',profile)

balanced_threshold=read('mirage/frozen_candidate.json')['threshold']
results={}
curves={}
fig, axes=plt.subplots(2,2,figsize=(12,8))
for column,(name,path) in enumerate([('Mirage','mirage/test.json'),('Transfer','transfer/predictions.json')]):
    rows=read(path)
    y=np.array([row['label'] for row in rows])
    modern=np.array([row['normalized']['branch_scores']['modern'] for row in rows])
    legacy=np.array([row['normalized']['branch_scores']['legacy'] for row in rows])
    methods={
        'original_raw':decisions(rows,'original'),
        'resize_router':decisions(rows,'normalized'),
        'resize_fixed_legacy_default':(legacy>.8605600703803945).astype(int),
        'resize_fixed_modern_default':(modern>.8991424286111647).astype(int),
        'resize_modern_balanced_dev':(modern>balanced_threshold).astype(int),
    }
    result={'methods':{key:metrics(y,value) for key,value in methods.items()},'profiles':{}}
    for budget,profile in profiles.items():
        scores=modern if profile.branch=='modern_clip' else legacy
        prediction=(scores>profile.threshold_raw).astype(int)
        result['profiles'][str(budget)]={'profile':profile.to_dict(),'metrics':metrics(y,prediction),'calibration':evaluate_profile(profile,scores,y)}
    candidate=methods['resize_modern_balanced_dev']
    result['paired_baselines']={key:paired(y,candidate,methods[key],20261126 if key=='original_raw' else 42) for key in ['original_raw','resize_router']}
    fpr,tpr,thresholds=roc_curve(y,modern,drop_intermediate=False)
    result['oracle_test_only']={str(b):{'max_empirical_tpr_at_or_below_fpr':float(tpr[fpr<=b].max()),'interpolated_tpr':float(np.interp(b,fpr,tpr))} for b in [.01,.05,.10]}
    sweep=[]
    for threshold in np.unique(np.r_[modern,0.,1.]):
        sweep.append(dict(threshold=float(threshold),fpr=float(np.mean(modern[y==0]>threshold)),tpr=float(np.mean(modern[y==1]>threshold))))
    coverage=[]
    profile=profiles[.05]
    probability=np.array([profile.calibrated_probability(s) for s in modern])
    margin=np.abs(probability-profile.threshold_calibrated)
    for cutoff in np.unique(np.r_[0.,margin]):
        pred=(modern>profile.threshold_raw).astype(int)
        pred[margin<cutoff]=-1
        coverage.append(dict(margin=float(cutoff),**metrics(y,pred)))
    curves[name]={'threshold_fpr_tpr':sweep,'coverage_risk_diagnostic':coverage}
    axes[0,column].plot([r['threshold'] for r in sweep],[r['fpr'] for r in sweep],label='FPR')
    axes[0,column].plot([r['threshold'] for r in sweep],[r['tpr'] for r in sweep],label='TPR')
    axes[0,column].set(xlabel='Raw score threshold',ylabel='Rate',title=name,xscale='symlog',xlim=(0,1))
    axes[0,column].legend()
    axes[1,column].plot([r['coverage'] for r in coverage],[r['selective_risk'] for r in coverage],label='5% development-budget profile')
    for key in ['original_raw','resize_router','resize_modern_balanced_dev']:
        record=result['methods'][key]
        axes[1,column].scatter(record['coverage'],record['selective_risk'],label=key)
    axes[1,column].set(xlabel='Coverage',ylabel='Error rate among decided inputs',ylim=(0,1),xlim=(0,1))
    axes[1,column].legend(fontsize=7)
    results[name]=result

fig.tight_layout()
fig.savefig(HERE/'operating_curves.png',dpi=160)
(HERE/'metrics.json').write_text(json.dumps(results,indent=2)+'\n')
(HERE/'curves.json').write_text(json.dumps(curves,indent=2)+'\n')
summary=read('mirage/summary.json')
summary.pop('paired_bootstrap_accuracy_delta_ci95',None)
summary['paired_baselines']=results['Mirage']['paired_baselines']
summary['same_resize_router_correct']=results['Mirage']['methods']['resize_router']['correct']
(BASE/'mirage/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for name,result in results.items():
    print(name)
    for budget,item in result['profiles'].items():
        print(budget,item['profile']['branch'],item['profile']['threshold_raw'],item['metrics']['tpr'],item['metrics']['fpr'],item['metrics']['fpr_wilson95'])
