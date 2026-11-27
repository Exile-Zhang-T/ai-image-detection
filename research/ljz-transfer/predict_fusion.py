"""Opt-in CLI for the frozen experimental fusion policy; never the default router."""
import argparse
import hashlib
import json
import os
import sys

from optimize_fusion import B, ROOT, OUT, read, scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    args=parser.parse_args()
    os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
    os.environ['HF_HUB_OFFLINE']='1'
    sys.path.insert(0,str(B/'.runtime/src'))
    from aidetect.system import SystemDetector
    from input_policy import normalize_image
    import torch
    import tempfile
    from pathlib import Path
    torch.set_num_threads(4)
    m=ROOT/'artifacts/models'
    model=SystemDetector(m/'clipdino_mean_latefusion_v1.npz',m/'openfake_modern_clip_v1.npz',m/'cifake32_clipdino_specialist_v1.npz',m/'domain_router_legacy_vs_modern_v1.npz',m/'legacy_calibration_v1.npz',device='cpu',allow_download=False)
    with tempfile.TemporaryDirectory() as directory:
        normalized=Path(directory)/'normalized.png'
        normalize_image(args.image,normalized)
        baseline=model.predict(normalized)
    p=read(OUT/'protocol.json');name=p['chosen'];cut=p['profiles'][name]['conservative'];branches=baseline['branch_scores']
    value=float(scores([dict(legacy=branches['legacy'],modern=branches['modern'])],name)[0])
    print(json.dumps(dict(experimental=True,policy_version='pr28-fusion-lowfpr-20261124-v1',policy=name,
                         protocol_sha256=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),
                         input_policy=p['input_policy'],model_score=value,calibrated_probability=None,
                         threshold=cut,decision='ai' if value>cut else 'real',baseline=baseline,
                         warning='Research-only low-FPR tradeoff; no universal FPR or calibration guarantee.'),indent=2))


if __name__=='__main__': main()
