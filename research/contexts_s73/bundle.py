"""Private S73 job specifications. Union of two checked manifests."""
from pathlib import Path
import json
import hashlib
from research.grounded_s60.bundle import configuration as previous
from .items import HERE,workload


def configuration(profile):
    conf=previous(profile,"gate","ru,en" if profile=="ar4" else "ar,fast")
    sources=json.loads((HERE.parent/"refine_s68"/"runtime.json").read_bytes())
    for name,value in sources.items():
        path=HERE.parents[1]/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=value:
            raise ValueError("stale S68 adapter: "+name)
    conf["files"]=sorted({*conf["files"],conf["entry"],*sources,"research/contexts_s73/items.py"})
    conf["entry"]="research/contexts_s73/gpu.py"
    raw=(HERE/"questions.jsonl").read_bytes()
    if raw!=workload().encode():
        raise ValueError("S73 instructions differ")
    conf["args"]=["/kaggle/temp/wassermark/questions.jsonl","/kaggle/temp/models",
                  "/kaggle/working/profile",hashlib.sha256(raw).hexdigest(),profile]
    return conf


if __name__=="__main__":
    for key in ("ar4","paired"):
        (HERE/(key+".json")).write_text(json.dumps(configuration(key),indent=2)+"\n")
