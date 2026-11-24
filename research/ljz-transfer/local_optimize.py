"""Target-domain adaptation experiment with a fixed held-out evaluation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ['HF_HOME'] = str(ROOT / '.cache/huggingface')
import concurrent.futures
import hashlib
import json
import random
import sys

import numpy as np
import torch
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix

sys.path.insert(0, str(ROOT / 'src'))
from aidetect.system import SystemDetector

OUT = ROOT / 'research/ljz-transfer/mirage'
OUT.mkdir(exist_ok=True)
protocol = json.loads((ROOT / 'research/ljz-transfer/initial/protocol.json').read_text())
repo, revision = protocol['dataset'], protocol['revision']
dev = protocol['samples']
excluded = {row['path'] for row in dev}
manifest_path = OUT / 'protocol.json'
if manifest_path.exists():
    test = json.loads(manifest_path.read_text())['test']
else:
    rng = random.Random(20261125)
    api = HfApi()
    test = []
    for domain in ['Animal', 'Human', 'Object', 'Scene']:
        for label, folder in [(0, '0_real'), (1, '1_fake')]:
            names = sorted(x.path for x in api.list_repo_tree(repo, path_in_repo=f'{domain}/{folder}', recursive=True, repo_type='dataset', revision=revision) if x.path.lower().endswith(('.jpg','.jpeg','.png')) and x.path not in excluded)
            test.extend(dict(path=name,label=label,domain=domain) for name in rng.sample(names,10))
    manifest_path.write_text(json.dumps(dict(dataset=repo,revision=revision,dev=dev,test=test,policy='RGB; preserve aspect ratio; maximum side 2048; PNG intermediate for every image',candidate='modern branch; threshold maximizing development balanced accuracy; smallest threshold on ties',test_seed=20261125),indent=2))

def download(item):
    path = hf_hub_download(repo,item['path'],repo_type='dataset',revision=revision)
    return item['path'], path

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    paths = dict(pool.map(download,dev+test))
print('Downloads complete',flush=True)
torch.set_num_threads(4)
m = ROOT/'artifacts/models'
detector = SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
original = {row['path']: row for row in json.loads((ROOT/'research/ljz-transfer/initial/predictions.json').read_text())}
def evaluate(samples, split):
    output = OUT/f'{split}.json'
    rows = json.loads(output.read_text()) if output.exists() else []
    done = {row['path'] for row in rows}
    for item in samples:
        if item['path'] in done:
            continue
        path = Path(paths[item['path']])
        row = dict(item,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        try:
            if split == 'dev':
                row['original'] = original[item['path']].get('result')
            else:
                try:
                    row['original'] = detector.predict(path)
                except ValueError as exc:
                    row['original_error'] = str(exc)
            with Image.open(path) as source:
                image = source.convert('RGB')
                image.thumbnail((2048,2048),Image.Resampling.LANCZOS)
                normalized = OUT/'input.png'
                image.save(normalized)
            row['normalized'] = detector.predict(normalized)
        except Exception as exc:
            row['error'] = repr(exc)
        rows.append(row)
        output.write_text(json.dumps(rows,indent=2))
        print(split,len(rows),item['path'],row.get('error','ok'),flush=True)
    return rows

dev_rows = evaluate(dev,'dev')
assert all('normalized' in r for r in dev_rows), 'Development failures require inspection'
scores = np.array([r['normalized']['branch_scores']['modern'] for r in dev_rows])
y = np.array([r['label'] for r in dev_rows])
thresholds = np.r_[np.nextafter(scores.min(),-np.inf),np.unique(scores)]
threshold = float(max(thresholds,key=lambda t: balanced_accuracy_score(y,scores>t)))
(OUT/'frozen_candidate.json').write_text(json.dumps(dict(branch='modern',threshold=threshold,development_balanced_accuracy=balanced_accuracy_score(y,scores>threshold)),indent=2))
print('Candidate frozen',threshold,flush=True)
test_rows = evaluate(test,'test')
assert all('normalized' in r for r in test_rows), 'Test failures require inspection'
assert not ({r['sha256'] for r in dev_rows} & {r['sha256'] for r in test_rows}), 'Exact content overlap'
y = np.array([r['label'] for r in test_rows])
scores = np.array([r['normalized']['branch_scores']['modern'] for r in test_rows])
pred = scores>threshold
baseline_correct = np.array([r.get('original',{}).get('decision') == ('ai' if r['label'] else 'real') if r.get('original') else False for r in test_rows])
candidate_correct = pred == y
rng = np.random.default_rng(20261126)
deltas=[]
for _ in range(5000):
    idx=np.r_[rng.choice(np.flatnonzero(y==0),40),rng.choice(np.flatnonzero(y==1),40)]
    deltas.append(float(np.mean(candidate_correct[idx])-np.mean(baseline_correct[idx])))
summary=dict(threshold=threshold,auroc=roc_auc_score(y,scores),balanced_accuracy=balanced_accuracy_score(y,pred),confusion_matrix=confusion_matrix(y,pred).tolist(),original_correct=int(baseline_correct.sum()),candidate_correct=int(candidate_correct.sum()),test_count=len(y),paired_bootstrap_accuracy_delta_ci95=np.quantile(deltas,[.025,.975]).tolist(),note='Original errors and abstentions count as unresolved/incorrect for end-to-end accuracy. Domain adaptation uses 80 labeled development images. CI is image-level within sampled strata.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
