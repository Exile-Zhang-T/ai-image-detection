"""Frozen cross-dataset test on a preselected CommunityForensics shard sample."""
import os
from pathlib import Path
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
import json,sys,hashlib,io,concurrent.futures
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(BASE/'.runtime/src'))
sys.path.insert(0,str(ROOT/'research/ljz-transfer'))
from aidetect.system import SystemDetector
from aidetect.adaptation import load_profile
from input_policy import normalize_image

OUT=BASE/'generalization';OUT.mkdir(exist_ok=True)
source={'dataset':'OwensLab/CommunityForensics-Eval','revision':'7d4a74a88d2cac93b513c0853bf92c260eaceea0'}
# Systematic equal-spaced clusters covering the full repository shard sequence.
shards=np.linspace(0,412,12,dtype=int).tolist()
files=[f'data/CompEval-{i:05d}-of-00413.parquet' for i in shards]
protocol=dict(**source,shards=files,sampling='12 equal-spaced shard clusters; all rows; duplicate hashes excluded',primary_profile=json.loads((BASE/'profile_validation/primary_profile.json').read_text()),empirical_profile=json.loads((BASE/'profile_validation/empirical_profile.json').read_text()),mirage_threshold=.01372787427365626,policy='RGB max-side-2048 Lanczos; no fitting on CommunityForensics',label_mapping={'0':'real','1':'AI'})
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
def download(name):
    path=hf_hub_download(source['dataset'],name,repo_type='dataset',revision=source['revision'])
    print('Downloaded',name,Path(path).stat().st_size,flush=True)
    return name,path
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    paths=list(pool.map(download,files))
torch.set_num_threads(4)
m=ROOT/'artifacts/models'
detector=SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
primary=load_profile(BASE/'profile_validation/primary_profile.json')
empirical=load_profile(BASE/'profile_validation/empirical_profile.json')
output=OUT/'predictions.json'
rows=json.loads(output.read_text()) if output.exists() else []
done={(r['shard'],r['row']) for r in rows}
seen={r['sha256'] for r in rows}
duplicates=[]
for name,path in paths:
    table=pq.read_table(path)
    for index in range(len(table)):
        if (name,index) in done:continue
        sample=table.slice(index,1).to_pylist()[0]
        data=sample['image_data'];digest=hashlib.sha256(data).hexdigest()
        if digest in seen:
            duplicates.append(dict(shard=name,row=index,sha256=digest));continue
        seen.add(digest)
        row={key:sample.get(key) for key in ['label','model_name','real_source','architecture','image_name']}
        row.update(shard=name,row=index,sha256=digest)
        try:
            with Image.open(io.BytesIO(data)) as image:
                original=OUT/'input.png'
                # File extension is immaterial to normalization; preserve source bytes.
                original.write_bytes(data)
            normalized=OUT/'normalized.png';normalize_image(original,normalized)
            result=detector.predict(normalized)
            score=result['branch_scores']['modern']
            row['result']=result
            row['primary']=primary.apply(score)
            row['empirical']=empirical.apply(score)
            row['mirage_decision']='ai' if score>.01372787427365626 else 'real'
        except Exception as exc:row['error']=repr(exc)
        rows.append(row)
        if len(rows)%25==0:
            output.write_text('[\n'+',\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n]\n');print('Inferred',len(rows),flush=True)
    output.write_text('[\n'+',\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n]\n')
(OUT/'duplicates.json').write_text(json.dumps(duplicates,indent=2))
def wilson(k,n):
    if n==0:return [None,None]
    z=1.95996398454;p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return [c-d,c+d]
def summarize(group):
    valid=[r for r in group if 'result' in r];y=np.array([r['label'] for r in valid]);real=y==0;fake=y==1
    result=dict(n=len(group),processed=len(valid),real=int(real.sum()),fake=int(fake.sum()))
    if len(set(y))==2:
        result['modern_auroc']=roc_auc_score(y,[r['result']['branch_scores']['modern'] for r in valid])
        result['legacy_auroc']=roc_auc_score(y,[r['result']['branch_scores']['legacy'] for r in valid])
    for key in ['result','primary','empirical','mirage_decision']:
        decision=np.array([r[key] if key=='mirage_decision' else r[key]['decision'] for r in valid]);fp=int(sum(real&(decision=='ai')));tp=int(sum(fake&(decision=='ai')))
        result[key]=dict(accuracy=float(np.mean(decision==np.where(y==1,'ai','real'))),tp=tp,fp=fp,tpr=tp/int(fake.sum()) if fake.any() else None,fpr=fp/int(real.sum()) if real.any() else None,fpr_wilson95=wilson(fp,int(real.sum())),abstentions=int(sum(decision=='abstain')))
    return result
summary={'overall':summarize(rows),'by_model':{name:summarize([r for r in rows if r['model_name']==name]) for name in sorted({r['model_name'] for r in rows})},'by_real_source':{name:summarize([r for r in rows if r['real_source']==name]) for name in sorted({r['real_source'] for r in rows})}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary['overall'],indent=2))
