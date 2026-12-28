"""One independent GPU post-check of the original DMark reader on B5q.

Only the already generated SciQ answers' public vocabulary IDs are needed.
The implementation is loaded from the same pinned upstream as B5d.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from research.dmark_fast import upstream


def run(data, out):
    if not torch.cuda.is_available():
        raise RuntimeError('the original DMark random table requires CUDA')
    with TemporaryDirectory() as source:
        module=upstream.load(source,download=True)
    config=module.Config(vocab_size=151936, ratio=.5, delta=2., key=3011, prebias=False, strategy='bidirectional')
    detector=module.Detector(config)
    result=[]
    checks=json.loads(data.read_bytes())
    if len(checks)!=36:
        raise ValueError('incomplete follow-up')
    for rec in checks:
        got=[]
        for ids in [rec['original'],rec['edited']]:
            _,z=detector.detect(torch.tensor(ids,dtype=torch.long),prompt_len=1)
            got.append(z)
        if abs(got[0]-rec['z'])>1e-8:
            raise ValueError('upstream scoring mismatch')
        result.append(dict(id=rec['id'],original=got[0],edited=got[1]))
    report=dict(data=hashlib.sha256(data.read_bytes()).hexdigest(),rows=result,
                revision=upstream.REVISION,torch=torch.__version__)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('DMark additional lexical edits verified',len(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
