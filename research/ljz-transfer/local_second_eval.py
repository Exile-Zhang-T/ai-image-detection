"""Evaluate frozen Mirage adaptation on a different dataset without fitting."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
os.environ['HF_HUB_OFFLINE']='1'
import json, io, hashlib, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from sklearn.metrics import roc_auc_score, confusion_matrix, balanced_accuracy_score
sys.path.insert(0,str(ROOT/'src'))
from aidetect.system import SystemDetector

out=ROOT/'research/ljz-transfer/transfer'
source=json.loads((out/'source.json').read_text())
from huggingface_hub import hf_hub_download
parquet_path=hf_hub_download(source['dataset'],source['parquet'],repo_type='dataset',revision=source['revision'])
table=pq.read_table(parquet_path)
labels=np.array(table['label'].to_pylist())
assert set(labels)=={0,1}
rng=np.random.default_rng(20261127)
indices=np.concatenate([rng.choice(np.flatnonzero(labels==value),100,replace=False) for value in [0,1]])
threshold=json.loads((ROOT/'research/ljz-transfer/mirage/frozen_candidate.json').read_text())['threshold']
(out/'protocol.json').write_text(json.dumps(dict(**source,seed=20261127,indices=indices.tolist(),source_label_mapping={'0':'fake','1':'real'},threshold=threshold,policy='RGB, max side 2048 Lanczos, PNG; modern branch; frozen from Mirage development',parquet_sha256=hashlib.sha256(Path(parquet_path).read_bytes()).hexdigest()),indent=2))
m=ROOT/'artifacts/models'
torch.set_num_threads(4)
detector=SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
output=out/'predictions.json'
rows=json.loads(output.read_text()) if output.exists() else []
done={r['index'] for r in rows}
for index in indices:
    index=int(index)
    if index in done: continue
    cell=table['image'][index].as_py()
    data=cell['bytes']
    row=dict(index=index,label=int(labels[index]==0),sha256=hashlib.sha256(data).hexdigest())
    try:
        with Image.open(io.BytesIO(data)) as image:
            row['size']=list(image.size)
            suffix='.jpg' if image.format=='JPEG' else '.png'
            original=out/('original'+suffix)
            original.write_bytes(data)
            rgb=image.convert('RGB')
            rgb.thumbnail((2048,2048),Image.Resampling.LANCZOS)
            normalized=out/'normalized.png'
            rgb.save(normalized)
        try: row['original']=detector.predict(original)
        except Exception as exc: row['original_error']=repr(exc)
        row['normalized']=detector.predict(normalized)
    except Exception as exc: row['error']=repr(exc)
    rows.append(row)
    output.write_text(json.dumps(rows,indent=2))
    print(len(rows),index,row.get('error','ok'),flush=True)
assert all('normalized' in r for r in rows)
y=np.array([r['label'] for r in rows])
scores=np.array([r['normalized']['branch_scores']['modern'] for r in rows])
pred=scores>threshold
summary={'n':len(rows),'auroc':roc_auc_score(y,scores),'threshold':threshold,'balanced_accuracy':balanced_accuracy_score(y,pred),'confusion_matrix':confusion_matrix(y,pred).tolist()}
from collections import Counter
for key in ['original','normalized']:
    good=[r for r in rows if r.get(key)]
    summary[key]={'processed':len(good),'correct':sum(r[key]['decision']==('ai' if r['label'] else 'real') for r in good),'routes':dict(Counter(r[key]['route'] for r in good)),'decisions_by_label':{str(v):dict(Counter(r[key]['decision'] for r in good if r['label']==v)) for v in [0,1]}}
summary['unique_hashes']=len({r['sha256'] for r in rows})
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
