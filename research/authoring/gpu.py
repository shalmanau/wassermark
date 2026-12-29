"""S25. Controlled first sentence as a prefix, never a post-hoc completion."""
import json
from pathlib import Path
import sys
import research.grounded_prose.generate as driver
from wassermark.qwen25 import chat_text


def initial(tok,r):
    text=chat_text(r['prompt'],r['system'])+r.get('prefix','')
    return tok.encode(text,add_special_tokens=False).ids


if __name__=="__main__":
    inp,directory,out=map(Path,sys.argv[1:4])
    if driver.digest(inp)!=sys.argv[4]:
        raise ValueError("Invalid input packet")
    jobs=[json.loads(line) for line in inp.read_text().splitlines()]
    assert len(jobs)==64 and all(bool(r['prefix'])==(r['arm']=='prefix') for r in jobs)
    driver.initial=initial
    driver.evaluate(jobs,directory,out,digest_data=driver.digest(inp),limit=192,temp=.6,experiment="S25")
