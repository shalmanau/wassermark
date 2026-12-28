"""Private TPU smoke test. No input texts, trained weights or secret keys."""
from importlib.metadata import version,PackageNotFoundError
import json
from pathlib import Path
import platform
import time
import urllib.request
import numpy as np


def probe(dest):
    meta=dict(python=platform.python_version(),seed=2091,libraries={})
    def save():
        dest.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for name in ('jax','jaxlib','flax','libtpu','torch','torch_xla','safetensors','transformers'):
        try:
            meta['libraries'][name]=version(name)
        except PackageNotFoundError:
            pass
    save()
    try:
        url='https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json'
        with urllib.request.urlopen(url,timeout=12) as res:
            meta['config']=json.loads(res.read(65536))['model_type']
    except Exception as exc:
        meta['config']=type(exc).__name__
    save()
    import jax
    import jax.numpy as jnp
    meta['devices']=[str(d.device_kind) for d in jax.devices()]
    meta['backend']=jax.default_backend()
    print('Backend',meta['backend'],meta['devices'],flush=True)
    save()
    if meta['backend']!='tpu':
        raise RuntimeError('No TPU in the requested kernel')
    rng=np.random.default_rng(meta['seed'])
    x=rng.standard_normal((256,12,384)).astype('float32')
    x/=np.linalg.norm(x,axis=2,keepdims=True)
    x=x.reshape(-1,384)
    k=rng.standard_normal((384,512)).astype('float32')
    ref=x.astype('float64')@k.astype('float64')
    tops=ref.reshape(256,12,-1).argmax(1)
    for label,dtype in [('high',jnp.float32),('bf16',jnp.bfloat16)]:
        @jax.jit
        def project(a,b):
            return jax.lax.dot_general(a,b,(((1,),(0,)),((),())),
                    precision=jax.lax.Precision.HIGHEST,preferred_element_type=jnp.float32)
        a,b=jnp.asarray(x,dtype),jnp.asarray(k,dtype)
        start=time.perf_counter()
        z=project(a,b).block_until_ready()
        elapsed=time.perf_counter()-start
        trials=[]
        for _ in range(12):
            start=time.perf_counter()
            z=project(a,b).block_until_ready()
            trials.append(time.perf_counter()-start)
        got=np.asarray(z)
        assert np.isfinite(got).all()
        wrong=int((got.reshape(256,12,-1).argmax(1)!=tops).sum())
        meta[label]=dict(compilation_and_first_seconds=elapsed,median_seconds=float(np.median(trials)),
             max_error=float(abs(got-ref).max()),wrong=wrong,total=int(tops.size))
        print(label,wrong,'out of',tops.size,flush=True)
        save()
    meta['passed']=meta['high']['wrong']<=tops.size*.001
    save()


if __name__=='__main__':
    probe(Path('probe.json'))
