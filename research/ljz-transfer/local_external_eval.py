import os
os.environ['HF_HOME'] = str(__import__('pathlib').Path(__file__).resolve().parents[2] / '.cache/huggingface')
import json, random, hashlib, sys, subprocess
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/ljz-transfer/initial'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / 'src'))
repo = 'Yunncheng/Mirage-Test'
api = HfApi()
revision = '820a191bb0844ae74a1bd9eb57b28268257a4053'
rng = random.Random(20261124)
manifest = []
for domain in ['Animal', 'Human', 'Object', 'Scene']:
    for label, folder in [(0, '0_real'), (1, '1_fake')]:
        entries = [x.path for x in api.list_repo_tree(repo, path_in_repo=f'{domain}/{folder}', recursive=True, repo_type='dataset', revision=revision) if x.path.lower().endswith(('.jpg', '.jpeg', '.png'))]
        for name in rng.sample(sorted(entries), 10):
            manifest.append(dict(path=name, label=label, domain=domain))
(OUT / 'protocol.json').write_text(json.dumps(dict(dataset=repo, revision=revision, seed=20261124, commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT,text=True).strip(), selection='10 per class per domain; fixed before inference', samples=manifest),indent=2))
from aidetect.system import SystemDetector
import torch
torch.set_num_threads(4)
m = ROOT / 'artifacts/models'
detector = SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=True)
rows=[]
for i, item in enumerate(manifest):
    path=hf_hub_download(repo, item['path'], repo_type='dataset', revision=revision)
    row=dict(item,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    try:
        row['result']=detector.predict(path)
    except Exception as exc:
        row['error']=repr(exc)
    rows.append(row)
    (OUT/'predictions.json').write_text(json.dumps(rows,indent=2))
    print(f'{i+1}/{len(manifest)} {item["path"]} {row.get("error",row.get("result",{}).get("decision"))}',flush=True)
from sklearn.metrics import roc_auc_score
good=[r for r in rows if 'result' in r]
summary={'attempted':len(rows),'errors':[r for r in rows if 'error' in r]}
for branch,threshold in [('legacy',float(detector.legacy_bundle['threshold'])),('modern',detector.modern.threshold)]:
    y=[r['label'] for r in good]; scores=[r['result']['branch_scores'][branch] for r in good]
    summary[branch]={'auroc':roc_auc_score(y,scores),'threshold':threshold,'tpr':sum(s>threshold for s,t in zip(scores,y) if t==1)/sum(y),'fpr':sum(s>threshold for s,t in zip(scores,y) if t==0)/(len(y)-sum(y))}
from collections import Counter
summary['system']={'routes':dict(Counter(r['result']['route'] for r in good)), 'decisions_by_label':{str(y):dict(Counter(r['result']['decision'] for r in good if r['label']==y)) for y in [0,1]}}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
