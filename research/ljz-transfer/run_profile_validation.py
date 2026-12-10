"""Predeclared local profile validation on unused dataset rows."""
import os
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
os.environ['HF_HUB_OFFLINE']='1'
import sys,json,hashlib,io
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.stats import binom
from dataclasses import replace
from huggingface_hub import hf_hub_download
import torch
sys.path.insert(0,str(BASE/'.runtime/src'))
sys.path.insert(0,str(ROOT/'research/ljz-transfer'))
from aidetect.system import SystemDetector
from aidetect.adaptation import fit_target_profile,save_profile
from input_policy import normalize_image

OUT=BASE/'profile_validation'
OUT.mkdir(exist_ok=True)
source=json.loads((ROOT/'research/ljz-transfer/transfer/source.json').read_text())
path=hf_hub_download(source['dataset'],source['parquet'],repo_type='dataset',revision=source['revision'],local_files_only=True)
table=pq.read_table(path)
prior=json.loads((ROOT/'research/ljz-transfer/transfer/predictions.json').read_text())
excluded={r['sha256'] for r in prior}
available={0:[],1:[]}
for i in range(len(table)):
    digest=hashlib.sha256(table['image'][i].as_py()['bytes']).hexdigest()
    if digest in excluded: continue
    excluded.add(digest)
    label=int(table['label'][i].as_py()==0)
    available[label].append(i)
rng=np.random.default_rng(20261128)
splits={'adaptation':[],'test':[]}
for label in [0,1]:
    indices=rng.permutation(available[label])
    assert len(indices)>=400
    splits['adaptation'].extend(indices[:200].tolist())
    splits['test'].extend(indices[200:400].tolist())
(OUT/'protocol.json').write_text(json.dumps(dict(source=source,seed=20261128,splits=splits,target_fpr=.05,confidence=.95,primary='one-sided binomial tolerance threshold from adaptation real scores',secondary='PR26 empirical quantile',selection='exact-byte exclusion before stratified split; no test tuning'),indent=2))
torch.set_num_threads(4)
m=ROOT/'artifacts/models'
detector=SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
def infer(split,profile=None):
    rows=[]
    for i in splits[split]:
        cell=table['image'][i].as_py();data=cell['bytes']
        with Image.open(io.BytesIO(data)) as image:
            original=OUT/('input.jpg' if image.format=='JPEG' else 'input.png')
        original.write_bytes(data)
        normalized=OUT/'normalized.png';normalize_image(original,normalized)
        result=detector.predict(normalized,target_profile=profile)
        rows.append(dict(index=i,label=int(table['label'][i].as_py()==0),sha256=hashlib.sha256(data).hexdigest(),result=result))
        (OUT/f'{split}.json').write_text('[\n'+',\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n]\n')
        if len(rows)%25==0:print(split,len(rows),flush=True)
    return rows
dev=infer('adaptation')
y=np.array([r['label'] for r in dev])
scores={name:np.array([r['result']['branch_scores'][key] for r in dev]) for name,key in [('legacy_fusion','legacy'),('modern_clip','modern')]}
empirical=fit_target_profile('second-dataset-local',scores,y,target_fpr=.05)
save_profile(OUT/'empirical_profile.json',empirical)
reals=np.sort(scores[empirical.branch][y==0]);n=len(reals)
k=next(k for k in range(1,n+1) if binom.cdf(k-1,n,.95)>=.95)
threshold=float(reals[k-1])
primary=replace(empirical,threshold_raw=threshold,threshold_calibrated=empirical.calibrated_probability(threshold))
save_profile(OUT/'primary_profile.json',primary)
(OUT/'tolerance_rule.json').write_text(json.dumps(dict(n_real=n,order_statistic=k,threshold=threshold,confidence=float(binom.cdf(k-1,n,.95)),assumption='IID real scores from the same target population; no cross-domain guarantee'),indent=2))
print('FROZEN',empirical.branch,empirical.threshold_raw,threshold,flush=True)
test=infer('test',primary)
def metrics(pred):
    truth=np.array([r['label'] for r in test]);pred=np.asarray(pred)
    return dict(accuracy=float(np.mean(pred==truth)),tpr=float(np.mean(pred[truth==1]==1)),fpr=float(np.mean(pred[truth==0]==1)),tp=int(sum((pred==1)&(truth==1))),fp=int(sum((pred==1)&(truth==0))))
test_scores=np.array([r['result']['model_score'] for r in test])
summary={'primary':metrics(test_scores>primary.threshold_raw),'empirical':metrics(test_scores>empirical.threshold_raw),'old_mirage_threshold':metrics(np.array([r['result']['branch_scores']['modern_clip'] for r in test])>.01372787427365626),'serving_agreement':all((r['result']['decision']=='ai')==(r['result']['model_score']>primary.threshold_raw) for r in test)}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
