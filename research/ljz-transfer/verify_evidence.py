"""Offline consistency audit of the published experiment evidence."""
import json,sys,hashlib,math
from pathlib import Path
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'.runtime/src'))
from aidetect.adaptation import load_profile
def equivalent(expected, actual):
 if isinstance(expected,dict):
  return isinstance(actual,dict) and expected.keys()==actual.keys() and all(equivalent(v,actual[k]) for k,v in expected.items())
 if isinstance(expected,float):
  return isinstance(actual,(float,int)) and math.isclose(expected,actual,rel_tol=1e-12,abs_tol=1e-12)
 return expected==actual
O=B/'generalization';read=lambda p:json.loads(p.read_text())
rows=read(O/'predictions.json');duplicates=read(O/'duplicates.json');provenance=read(O/'provenance.json');audit=read(O/'audit.json')
assert len(rows)==1494 and len(duplicates)==12
assert len({r['sha256'] for r in rows})==1494
assert len(rows)+len(duplicates)==sum(x['rows'] for x in provenance['files'])==1506
assert all(x['lfs_hash_verified'] and x['sha256']==x['hf_lfs_cache_key'] for x in provenance['files'])
assert not audit['exact_prior_overlaps'] and not audit['errors']
for key in ['primary','empirical']:
 profile=load_profile(B/'profile_validation'/(key+'_profile.json'))
 for r in rows:assert equivalent(r[key],profile.apply(r['result']['branch_scores']['modern']))
prior={r['sha256'] for folder in ['initial','mirage','transfer','profile_validation'] for p in (B/folder).glob('*.json') for r in (read(p) if isinstance(read(p),list) else []) if isinstance(r,dict) and 'sha256'in r}
assert not prior&{r['sha256'] for r in rows}
result=dict(status='passed',unique_predictions=len(rows),duplicate_rows=len(duplicates),profile_decisions_verified=2*len(rows),exact_prior_overlaps=0,note='Saved-output audit, not fresh inference or independent file re-download')
(O/'package_verification.json').write_text(json.dumps(result,indent=2));print(result)
