"""S17-G paired Qwen2.5 / Fast-dLLM v2 experiment."""
import json
from pathlib import Path
import sys
from research.grounded_prose.generate import digest, evaluate

if __name__=="__main__":
    inp, directory, out = map(Path, sys.argv[1:4])
    if digest(inp)!=sys.argv[4]:
        raise ValueError("Invalid source layout")
    jobs=[json.loads(line) for line in inp.read_text().splitlines()]
    if len(jobs)!=64 or len({(j['arm'],j['source']) for j in jobs})!=64:
        raise ValueError("Incomplete paired job")
    evaluate(jobs,directory,out,digest_data=digest(inp),limit=192,temp=.6,experiment="S17-G")
