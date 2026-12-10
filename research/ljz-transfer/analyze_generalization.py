"""Summarize frozen cross-source evidence without selecting thresholds."""
from pathlib import Path
import json, hashlib
import numpy as np
BASE=Path(__file__).resolve().parent; R=BASE.parents[1]; O=BASE/'generalization'
rows=json.loads((O/'predictions.json').read_text()); summary=json.loads((O/'summary.json').read_text()); protocol=json.loads((O/'protocol.json').read_text())
valid=[r for r in rows if 'result' in r]
# Fixed artifact thresholds: diagnostic ablations, not test-fitted operating points.
ablations={}
for branch,artifact in [('legacy','clipdino_mean_latefusion_v1.npz'),('modern','openfake_modern_clip_v1.npz')]:
    threshold=float(np.load(R/'artifacts/models'/artifact,allow_pickle=False)['threshold'])
    y=np.array([r['label'] for r in valid]);d=np.array([r['result']['branch_scores'][branch]>threshold for r in valid]);real=y==0;fake=y==1
    ablations[branch]=dict(threshold=threshold,accuracy=float(np.mean(d==y)),fpr=float(d[real].mean()),tpr=float(d[fake].mean()))
(O/'fixed_branch_ablations.json').write_text(json.dumps(ablations,indent=2))
prior=set()
for folder in ['initial','mirage','transfer','profile_validation']:
    for path in (BASE/folder).glob('*.json'):
        value=json.loads(path.read_text())
        if isinstance(value,list):prior.update(r['sha256'] for r in value if isinstance(r,dict) and 'sha256' in r)
overlap=[r['sha256'] for r in rows if r['sha256'] in prior]
# Cluster bootstrap is sensitivity analysis: systematic shard selection is not a probability sample.
rng=np.random.default_rng(20261129); clusters=sorted({r['shard'] for r in valid}); groups={s:[r for r in valid if r['shard']==s] for s in clusters}
boot=[]
for _ in range(2000):
    sample=[r for s in rng.choice(clusters,len(clusters),replace=True) for r in groups[s]]
    real=[r for r in sample if r['label']==0]; fake=[r for r in sample if r['label']==1]
    if real and fake:boot.append([sum(r['primary']['decision']=='ai' for r in real)/len(real),sum(r['primary']['decision']=='ai' for r in fake)/len(fake)])
extra=dict(prior_hash_count=len(prior),exact_prior_overlaps=overlap,errors=[{k:r.get(k) for k in ['shard','row','error']} for r in rows if 'error' in r],primary_cluster_bootstrap95=np.quantile(boot,[.025,.975],axis=0).tolist(),bootstrap_columns=['fpr','tpr'],seed=20261129,iterations=2000)
(O/'audit.json').write_text(json.dumps(extra,indent=2))
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def table(m):
    out=['| Frozen policy | Accuracy | AI TPR | Real FPR (Wilson 95%) | Abstentions |','|---|---:|---:|---:|---:|']
    for k,label in [('result','Original router, same resize'),('mirage_decision','Mirage BA threshold'),('empirical','Other-source empirical 5% profile'),('primary','Other-source conservative primary')]:
        x=m[k];ci=x['fpr_wilson95'];out.append(f"| {label} | {pct(x['accuracy'])} | {pct(x['tpr'])} | {pct(x['fpr'])} ({pct(ci[0])}–{pct(ci[1])}) | {x['abstentions']} |")
    return '\n'.join(out)
m=summary['overall']
lines=['# Frozen cross-dataset generalization — 2026-11-24','',
'Research evidence only. No merge or production threshold change. Windows discrepancy testing is deferred at the user’s request.','',
'## Protocol','',f"Dataset: [{protocol['dataset']}](https://huggingface.co/datasets/{protocol['dataset']}/tree/{protocol['revision']}). Pinned revision `{protocol['revision']}`. Twelve equal-spaced shard clusters were selected before scoring; all rows were attempted and exact byte duplicates excluded. This is a systematic cluster sample, not the full benchmark or a random representative sample. Publisher labels are used (0 real, 1 AI). Non-commercial research/educational use.", '',
'All four policies use the same experimental RGB / longest-side-2048 Lanczos input. The primary and empirical profiles were frozen on a different dataset before this evaluation. No CommunityForensics labels or scores selected branches, thresholds, calibration, or preprocessing. The old Mirage threshold is a historical comparator. Original router may abstain; abstentions count as incorrect in overall accuracy.', '',
f"Processed {m['processed']} / {m['n']} unique attempted images: {m['real']} real and {m['fake']} AI. Failures: {m['n']-m['processed']}. Exact-byte overlaps with {len(prior)} previously recorded external/adaptation hashes: {len(overlap)}. This does not verify perceptual or original model-training overlap.", '',
'## Overall', '',table(m),'',f"Modern AUROC: {m.get('modern_auroc',float('nan')):.4f}; legacy AUROC: {m.get('legacy_auroc',float('nan')):.4f}.", '',
'## Fixed branch ablations', '',
'These use thresholds already stored in the original artifacts; they were not selected on this dataset.', '',
'| Branch | Artifact threshold | Accuracy | Real FPR | AI TPR |','|---|---:|---:|---:|---:|',
*[f"| {k} | {v['threshold']:.8f} | {pct(v['accuracy'])} | {pct(v['fpr'])} | {pct(v['tpr'])} |" for k,v in ablations.items()], '',
'## Paired real-source strata', '',
'The source field denotes the real dataset paired with each generator; it is not independent provenance verification. Class counts and per-class rates matter more than raw accuracy in these imbalanced strata.','',
'| Paired source | Real | AI | Primary FPR | Primary TPR | Modern AUROC |','|---|---:|---:|---:|---:|---:|']
for name,v in summary['by_real_source'].items():lines.append(f"| {name} | {v['real']} | {v['fake']} | {pct(v['primary']['fpr'])} | {pct(v['primary']['tpr'])} | {v.get('modern_auroc','N/A')} |")
lines+=['','## Publisher model-name strata','','Model-name groups with only real images provide no generator detection evidence.','', '| Model-name group | Real | AI | Primary TPR |','|---|---:|---:|---:|']
for name,v in summary['by_model'].items():lines.append(f"| {name} | {v['real']} | {v['fake']} | {pct(v['primary']['tpr'])} |")
lo,hi=extra['primary_cluster_bootstrap95']
lines+=['','## Decision and next optimization scope', '',
'The frozen modern-only profiles reduce observed false positives, but lose substantial AI recall versus the original router. Do not replace the default system on this evidence. Legacy AUROC exceeds modern AUROC on this sample, reversing the earlier external-dataset ranking; branch utility is distribution dependent.', '',
'The primary profile detects only 1/122 DFGAN images and 18/126 IdeogramV2 images. Overall low FPR is partly driven by 294 RAISE real images with no false positives: LAION alone has 21/491 false positives (4.28%). COCO has only 3 real images, and stable_cascade only 4 AI images; these cannot support stable source-specific claims. No FFHQ coverage was obtained in this sample.', '',
'Next experiments should use a separately declared development set spanning legacy GAN and modern generators, with real-source grouping, to compare branch selection or fusion under a fixed FPR budget. Keep this evaluation as an observed diagnostic set; reserve another untouched test for any new candidate. A source-specific configuration can be offered only where independently validated; no universal low-FPR promise is justified.', '',
'## Interpretation limits','',f"Primary shard-cluster bootstrap sensitivity range (2,000 resamples): FPR {pct(lo[0])}–{pct(hi[0])}; TPR {pct(lo[1])}–{pct(hi[1])}. Wilson intervals assume independent image outcomes; shared source and generator clusters can invalidate that assumption. Twelve systematically selected clusters are insufficient for a representative population confidence claim. Bootstrap ranges are diagnostic, not a correction for biased sampling.",'',
'A 5% adaptation target is not a universal FPR guarantee. Low false positives with low AI detection is a tradeoff, not successful universal detection. Do not adjust thresholds on this test and call the resulting numbers independent validation. Future optimization requires separate development data and another untouched test set. Training-data contamination and pretrained-backbone overlap remain unverified.','',
'## Reproduction and artifacts','',
'See ../REPRODUCE.md. Run `run_generalization.py`, then `analyze_generalization.py` from this research directory. The inference runner requires isolated PR #26 compatibility runtime and cached backbone/model artifacts. `protocol.json` contains frozen profiles and selected shards; `predictions.json` contains per-image scores, labels, source metadata and SHA-256; `summary.json` contains all policy metrics; `audit.json` contains overlap, error and cluster sensitivity checks. `provenance.json` contains SHA-256 verification for all 12 parquet files, code/model hashes and package versions. The 1,506 source rows yielded 1,494 unique images and 12 excluded exact duplicates. No dataset images are intended for Git upload.']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(m,indent=2));print(json.dumps(extra,indent=2))
