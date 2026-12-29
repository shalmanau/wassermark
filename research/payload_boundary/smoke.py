"""Non-generative smoke test of the packed sampler on fixed synthetic logits."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch

from research.payload_boundary import gpu
from wassermark.walsh_local import LocalClasses


def smoke(data,vocab):
    tok = gpu.Tokenizer.from_file(str(vocab))
    jobs = list(map(json.loads,data.read_bytes().splitlines()))
    gpu.verify(jobs)
    init = [gpu.driver.initial(tok,j) for j in jobs]
    assert len({tuple(x) for x in init})==12
    scores = torch.full((1,1,151646),-40.)
    ids = tok.encode("в начале дня свет проникает сквозь окно и вокруг становится тепло",
                     add_special_tokens=False).ids
    scores[0,0,ids] = 0.
    model = lambda **kwargs: SimpleNamespace(logits=scores,past_key_values=None)
    net = SimpleNamespace(model=model,device=torch.device("cpu"),family="ar",tokenizer=tok)
    classes = {"local":LocalClasses(tok)}
    for j in jobs[:4]:
        a = gpu.driver.sample(net,j,gpu.driver.initial(tok,j),classes,12,gpu.TEMP)
        b = gpu.driver.sample(net,j,gpu.driver.initial(tok,j),classes,12,gpu.TEMP)
        assert a["ids"]==b["ids"] and a["tokens"]==a["forwards"]==a["decisions"]==12
        assert 0<=a["aligned"]<=a["raced"]<=a["tokens"]
        assert a["key"]==j["key"] and a["payload"]==j["payload"] and a["bits"]==j["bits"]
        json.dumps(a,allow_nan=False)
    print("S38-G 48 prompt stamps, 4x2 smoke paths and JSON serialization OK")


if __name__=="__main__":
    smoke(*map(Path,sys.argv[1:3]))
