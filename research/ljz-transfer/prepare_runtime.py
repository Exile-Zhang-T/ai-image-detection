"""Prepare an isolated pinned runtime; optional public artifact downloads."""
import argparse, hashlib, io, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[1]
BASE='263588f33227357c4a035dce72548333b7f08465'
p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');args=p.parse_args()
runtime=B/'.runtime';runtime.mkdir(exist_ok=True)
archive=subprocess.check_output(['git','archive',BASE,'src','scripts','tests'],cwd=R)
with tarfile.open(fileobj=io.BytesIO(archive)) as tar:tar.extractall(runtime,filter='data')
for f in (B/'pr26_compat').rglob('*.py'):
 dest=runtime/f.relative_to(B/'pr26_compat');dest.parent.mkdir(parents=True,exist_ok=True)
 # Git's Windows checkout/archive conversion must not change the pinned source hash.
 dest.write_bytes(f.read_bytes().replace(b'\r\n',b'\n'))
expected=json.loads((B/'generalization/provenance.json').read_text())
for name,digest in expected['model_sha256'].items():
 assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,f'Model artifact mismatch: {name}'
for name in ['src/aidetect/system.py','src/aidetect/adaptation.py']:
 assert hashlib.sha256((runtime/name).read_bytes()).hexdigest()==expected['code_sha256']['local_profile_integration/'+name]
print('Prepared pinned base + PR #26 runtime; model and serving-code hashes verified.')
if args.download:
 os.environ['HF_HOME']=str(R/'.cache/huggingface')
 from huggingface_hub import hf_hub_download
 for src,names in [(json.loads((B/'transfer/source.json').read_text()),None),(json.loads((B/'generalization/protocol.json').read_text()),'shards')]:
  for name in src[names] if names else [src['parquet']]:
   hf_hub_download(src['dataset'],name,repo_type='dataset',revision=src['revision'])
 sys.path.insert(0,str(runtime/'src'))
 from aidetect.system import SystemDetector
 m=R/'artifacts/models'
 SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=True)
 print('Dataset and official backbone caches are ready.')
