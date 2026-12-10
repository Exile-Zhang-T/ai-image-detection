"""Frozen low-FPR fusion pilot; old outputs are development data, never test data."""
import argparse
import base64
import concurrent.futures
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request
import urllib.error
import warnings

import numpy as np
from scipy.special import logit, expit
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
OUT = B / 'fusion_validation'
CACHE = ROOT / '.cache' / 'fusion-validation'
DATASET = 'OwensLab/CommunityForensics-Eval'
REVISION = '7d4a74a88d2cac93b513c0853bf92c260eaceea0'
SEED = 2026112407
CANDIDATES = ['legacy', 'modern', 'logit25', 'logit50', 'logit75', 'max', 'min']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def scores(rows, candidate):
    legacy = np.array([r['legacy'] for r in rows])
    modern = np.array([r['modern'] for r in rows])
    if candidate == 'legacy': return legacy
    if candidate == 'modern': return modern
    if candidate == 'max': return np.maximum(legacy, modern)
    if candidate == 'min': return np.minimum(legacy, modern)
    w = int(candidate[5:]) / 100
    return expit((1-w)*logit(np.clip(legacy, 1e-12, 1-1e-12)) + w*logit(np.clip(modern, 1e-12, 1-1e-12)))


def threshold(real, conservative=False):
    real = np.sort(np.asarray(real))
    if not len(real): raise ValueError('No calibration reals')
    if conservative:
        indices = [k for k in range(1, len(real)+1) if binom.cdf(k-1, len(real), .95) >= .95]
        if not indices: raise ValueError('Insufficient calibration reals for order statistic')
        return float(real[indices[0]-1])
    return float(np.quantile(real, .95, method='higher'))


def wilson(k, n):
    if not n: return None
    z=1.95996398454; p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den; d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(c-d), float(c+d)]


def metrics(rows, value, cut):
    y=np.array([r['label'] for r in rows]); pred=np.asarray(value)>cut
    nr=int(sum(y==0)); nf=int(sum(y==1)); fp=int(sum(pred & (y==0))); tp=int(sum(pred & (y==1)))
    return dict(n=len(y),real=nr,ai=nf,fp=fp,tp=tp,accuracy=float(np.mean(pred==y)),
                fpr=fp/nr if nr else None,tpr=tp/nf if nf else None,
                fpr_wilson95=wilson(fp,nr),tpr_wilson95=wilson(tp,nf),
                auroc=float(roc_auc_score(y,value)) if nr and nf else None)


def development():
    rows=[]; seen=set()
    for name in ['generalization/predictions.json','profile_validation/adaptation.json','profile_validation/test.json']:
        for r in read(B/name):
            if r['sha256'] in seen: continue
            seen.add(r['sha256']); s=r['result']['branch_scores']
            rows.append(dict(sha256=r['sha256'],label=r['label'],legacy=s.get('legacy',s.get('legacy_fusion')),
                             modern=s.get('modern',s.get('modern_clip')),source=r.get('real_source','other_dataset'),
                             model=r.get('model_name','other_dataset'),origin=name))
    return rows


def freeze():
    if (OUT/'protocol.json').exists(): raise RuntimeError('Protocol exists; refusing to overwrite frozen experiment')
    rows=development(); selection=[]; calibration=[]
    # Stratified deterministic disjoint split, independent of scores.
    rng=np.random.default_rng(SEED)
    for group in sorted({(r['source'],r['label']) for r in rows}):
        bucket=[r for r in rows if (r['source'],r['label'])==group]
        order=rng.permutation(len(bucket)); split=max(1,int(.6*len(bucket)))
        selection.extend(bucket[i] for i in order[:split]); calibration.extend(bucket[i] for i in order[split:])
    comparison=[]
    for name in CANDIDATES:
        value=scores(selection,name); cut=threshold(value[[r['label']==0 for r in selection]])
        m=metrics(selection,value,cut)
        recalls=[]
        for source in sorted({r['source'] for r in selection}):
            mask=np.array([r['source']==source and r['label']==1 for r in selection])
            if sum(mask)>=20: recalls.append(float(np.mean(value[mask]>cut)))
        comparison.append(dict(candidate=name,selection_threshold=cut,macro_source_tpr=float(np.mean(recalls)),**m))
    chosen=max(comparison,key=lambda m:(m['macro_source_tpr'],m['tpr'],-CANDIDATES.index(m['candidate'])))['candidate']
    profiles={}
    for name in CANDIDATES:
        real=scores([r for r in calibration if r['label']==0],name)
        profiles[name]=dict(empirical=threshold(real),conservative=threshold(real,True))
    old_names={r['image_name'] for r in read(B/'generalization/predictions.json')}
    prior_hashes=set()
    for folder in ['initial','mirage','transfer','profile_validation','generalization']:
        for path in (B/folder).glob('*.json'):
            data=read(path)
            if isinstance(data,list): prior_hashes.update(r['sha256'] for r in data if isinstance(r,dict) and 'sha256' in r)
    # Row indices are frozen before any new image, label or score is read.
    offsets=np.random.default_rng(SEED+1).choice(51836,600,replace=False).tolist()
    protocol=dict(dataset=DATASET,revision=REVISION,seed=SEED,test_offsets=offsets,chosen=chosen,profiles=profiles,
                  selection=comparison,selection_n=len(selection),calibration_n=len(calibration),
                  calibration_real=sum(r['label']==0 for r in calibration),
                  selection_hashes=[r['sha256'] for r in selection],calibration_hashes=[r['sha256'] for r in calibration],
                  excluded_prior_hashes=sorted(prior_hashes),excluded_prior_names=sorted(old_names),
                  input_policy='RGB longest-side <=2048 Lanczos PNG, same for all policies',
                  selection_objective='mean source-stratum TPR (>=20 AI) at pooled empirical 5% selection FPR',
                  primary='chosen candidate, independent calibration conservative threshold; strict >',
                  limits=['Historical macOS scores are development data; fresh Windows CPU scores may drift.',
                          'Same benchmark new samples, not unseen dataset or generator guarantee.',
                          'Viewer API is not revision-addressable; current repository SHA checked before/after download.',
                          'Calibration source dependence invalidates a universal IID FPR guarantee.',
                          'All results are diagnostic after this single frozen test; no test retuning.'])
    save(OUT/'protocol.json',protocol)
    print('FROZEN',chosen,'calibration reals',protocol['calibration_real'],profiles[chosen],flush=True)


def fetch_json(url):
    with urllib.request.urlopen(url,timeout=90) as response: return json.load(response)


def download():
    p=read(OUT/'protocol.json');CACHE.mkdir(parents=True,exist_ok=True)
    meta=fetch_json(f'https://huggingface.co/api/datasets/{DATASET}')
    if meta['sha']!=REVISION: raise RuntimeError('Dataset revision changed; refuse unpinned viewer data')
    def one(offset):
        path=CACHE/f'{offset}.json'
        if path.exists(): return read(path)
        failure=CACHE/f'{offset}.failure.json'
        if failure.exists(): return read(failure)
        for attempt in range(6):
            try:
                data=fetch_json(f'https://datasets-server.huggingface.co/rows?dataset={DATASET}&config=default&split=CompEval&offset={offset}&length=1')
                record=data['rows'][0]
                if record['row_idx']!=offset or record.get('truncated_cells'): raise ValueError('Wrong/truncated row')
                row=record['row'];raw=base64.b64decode(row.pop('image_data'),validate=True)
                digest=hashlib.sha256(raw).hexdigest(); row.update(offset=offset,sha256=digest)
                (CACHE/f'{offset}.image').write_bytes(raw);save(path,row);return row
            except Exception as exc:
                if isinstance(exc,urllib.error.HTTPError) and exc.code==500:
                    detail=exc.read().decode(errors='replace')
                    if 'Scan size limit exceeded' in detail:
                        failure=dict(offset=offset,error=detail,reason='viewer_scan_limit')
                        save(CACHE/f'{offset}.failure.json',failure)
                        return failure
                if attempt==5:return dict(offset=offset,error=repr(exc))
                delay=60 if isinstance(exc,urllib.error.HTTPError) and exc.code==429 else 2*(attempt+1)
                print('Download retry',offset,repr(exc),'backoff',delay,flush=True)
                time.sleep(delay)
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(one,p['test_offsets']):
            results.append(result)
            save(OUT/'download_progress.json',results)
            if len(results)%25==0: print('Downloaded',len(results),'errors',sum('error' in r for r in results),flush=True)
    end=fetch_json(f'https://huggingface.co/api/datasets/{DATASET}')
    if end['sha']!=REVISION:raise RuntimeError('Dataset changed during download')
    save(OUT/'download_manifest.json',dict(revision_before=meta['sha'],revision_after=end['sha'],rows=results))


def infer():
    os.environ['HF_HOME']=str(ROOT/'.cache/huggingface');os.environ['HF_HUB_OFFLINE']='1'
    sys.path.insert(0,str(B/'.runtime/src'))
    from aidetect.system import SystemDetector
    from input_policy import normalize_image
    import torch
    torch.set_num_threads(4)
    p=read(OUT/'protocol.json')
    manifest=read(OUT/'download_manifest.json')['rows'] if (OUT/'download_manifest.json').exists() else read(OUT/'download_progress.json')
    path=OUT/'predictions.json'; results=read(path) if path.exists() else []
    done={r['offset'] for r in results};seen=set(p['excluded_prior_hashes'])|{r['sha256'] for r in results if 'sha256' in r}
    m=ROOT/'artifacts/models'
    model=SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
    excluded=[]
    for item in manifest:
        if item['offset'] in done: continue
        if 'error' in item: excluded.append(item); continue
        if item['sha256'] in seen or item['image_name'] in p['excluded_prior_names']:
            excluded.append(dict(offset=item['offset'],sha256=item['sha256'],reason='prior exact hash, prior image name, or duplicate'));continue
        seen.add(item['sha256']); row=dict(item)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                normalize_image(CACHE/f"{item['offset']}.image",CACHE/'normalized.png')
                result=model.predict(CACHE/'normalized.png')
            row['warnings']=[str(w.message) for w in caught]
            s=result['branch_scores']
            row.update(result=result,legacy=s['legacy'],modern=s['modern'])
        except Exception as exc: row['error']=repr(exc)
        results.append(row);save(path,results)
        if len(results)%20==0: print('Inferred',len(results),'errors',sum('error' in r for r in results),flush=True)
    save(OUT/'exclusions.json',excluded)
    tracked=[B/'optimize_fusion.py',B/'input_policy.py',*list((B/'.runtime/src/aidetect').glob('*.py')),*m.glob('*.npz')]
    save(OUT/'environment.json',dict(platform=platform.platform(),python=sys.version,dependencies={k:importlib.metadata.version(k) for k in ['torch','transformers','numpy','Pillow','scipy','scikit-learn']},
                                    protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
                                    code_model_sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in tracked},
                                    backbone_snapshots={name:[f.name for f in (ROOT/'.cache/huggingface/hub'/name/'snapshots').iterdir()] for name in ['models--openai--clip-vit-base-patch32','models--facebook--dinov2-small']}))


def report():
    p=read(OUT/'protocol.json');all_rows=read(OUT/'predictions.json');rows=[r for r in all_rows if 'result' in r]
    result={}
    for name in CANDIDATES:
        for mode,cut in p['profiles'][name].items():result[f'{name}_{mode}']=metrics(rows,scores(rows,name),cut)
    y=np.array([r['label'] for r in rows]);decision=np.array([r['result']['decision'] for r in rows])
    nr=int(sum(y==0));nf=int(sum(y==1));fp=int(sum((y==0)&(decision=='ai')));tp=int(sum((y==1)&(decision=='ai')))
    result['original_router']=dict(n=len(rows),real=nr,ai=nf,fp=fp,tp=tp,accuracy=float(np.mean(decision==np.where(y,'ai','real'))),
                                  tpr=tp/nf,fpr=fp/nr,abstentions=int(sum(decision=='abstain')),fpr_wilson95=wilson(fp,nr),tpr_wilson95=wilson(tp,nf))
    for key,fn in [('pr28_primary','primary_profile.json'),('pr28_empirical','empirical_profile.json')]:
        result[key]=metrics(rows,scores(rows,'modern'),read(B/'profile_validation'/fn)['threshold_raw'])
    chosen=p['chosen'];cut=p['profiles'][chosen]['conservative']
    groups={field:{str(g):metrics([r for r in rows if r[field]==g],scores([r for r in rows if r[field]==g],chosen),cut) for g in sorted({r[field] for r in rows})} for field in ['real_source','model_name']}
    # Conditional paired uncertainty on the available subset; not a population guarantee.
    primary_decision=scores(rows,chosen)>cut
    old_decision=scores(rows,'modern')>read(B/'profile_validation/primary_profile.json')['threshold_raw']
    rng=np.random.default_rng(SEED+2);paired={}
    for label,metric_name in [(0,'fpr'),(1,'tpr')]:
        delta=primary_decision[y==label].astype(float)-old_decision[y==label].astype(float)
        draws=np.mean(rng.choice(delta,size=(2000,len(delta)),replace=True),axis=1)
        paired[metric_name]=dict(delta=float(delta.mean()),image_bootstrap95=np.quantile(draws,[.025,.975]).tolist(),
                                gained=int(sum(delta>0)),lost=int(sum(delta<0)))
    manifest=read(OUT/'download_manifest.json')['rows'] if (OUT/'download_manifest.json').exists() else read(OUT/'download_progress.json')
    complete=(OUT/'download_manifest.json').exists() and len(manifest)==len(p['test_offsets'])
    output=dict(chosen=chosen,primary=f'{chosen}_conservative',metrics=result,groups=groups,attempted=len(all_rows),errors=sum('error' in r for r in all_rows),excluded=len(read(OUT/'exclusions.json')),
                download_complete=complete,download_attempted=len(manifest),download_failures=sum('error' in r for r in manifest),
                primary_vs_pr28_primary=paired)
    save(OUT/'summary.json',output)
    lines=['# Frozen fusion validation — 2026-11-24','',f"Selected on historical development data: **{chosen}**; conservative threshold **{cut:.10f}**.",'',
           f"Fresh Windows CPU inference: {len(rows)} successful images ({nr} real / {nf} AI), {output['errors']} inference errors. Predeclared 600 offsets; {output['excluded']} exclusions/download failures.",
           f"Download complete: {complete}; attempted {len(manifest)}/600 offsets; {output['download_failures']} download failures. Missing images can create selection bias; this is not full-benchmark performance.",'',
           '| Policy | Accuracy | AI TPR | Real FPR | FPR Wilson 95% |','|---|---:|---:|---:|---|']
    for key in ['original_router','pr28_primary','pr28_empirical','legacy_conservative','modern_conservative',f'{chosen}_conservative',f'{chosen}_empirical']:
        v=result[key];ci=v['fpr_wilson95'];lines.append(f"| {key} | {v['accuracy']:.2%} | {v['tpr']:.2%} | {v['fpr']:.2%} | {ci[0]:.2%}–{ci[1]:.2%} |")
    lines+=['','## Paired comparison to PR #28 conservative profile','']
    for key,v in paired.items():
        lo,hi=v['image_bootstrap95'];lines.append(f"- {key.upper()} difference: {100*v['delta']:+.2f} percentage points; image-bootstrap 95% interval [{100*lo:+.2f}, {100*hi:+.2f}]. Gained {v['gained']}, lost {v['lost']} positive decisions.")
    lines+=['','These intervals are conditional on available images and ignore source/generator dependence. They do not establish population-level improvement.']
    lines+=['','## Limits','',*['- '+s for s in p['limits']],'- Baseline abstentions count as incorrect in all-input accuracy. Report failures separately; no missing rows silently counted as successful.',
            '- Unlike the original PR28 profiles, this candidate uses historical CommunityForensics labels for development. It is target-benchmark adaptation, not a new zero-shot cross-dataset improvement. Same-calibration legacy/modern controls are reported to separate fusion from calibration changes.',
            '- Alternative candidates are sensitivity diagnostics only; the primary was selected before new data access. No production policy is changed.',
            '- Per-source/model rates, including sparse groups, are in summary.json; downloaded bytes remain in the ignored cache.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(output['metrics'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','download','infer','report']);args=parser.parse_args()
    globals()[args.stage]()
