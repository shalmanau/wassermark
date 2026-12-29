"""S31-G. Run the fixed batch once per model. The same sampler in all three arms."""
from collections import Counter
import json
from pathlib import Path
import sys
import research.grounded_prose.generate as driver


if __name__=="__main__":
    inp,directory,out=map(Path,sys.argv[1:4])
    if driver.digest(inp)!=sys.argv[4]:
        raise ValueError("Invalid input packet")
    jobs=[json.loads(line) for line in inp.read_text().splitlines()]
    assert len(jobs)==48 and Counter(r['arm'] for r in jobs)==dict(core=16,direct=16,control=16)
    assert all(not r['prefix'] and r['channel']=='plain' for r in jobs)
    driver.evaluate(jobs,directory,out,digest_data=driver.digest(inp),limit=192,temp=.6,experiment="S31-G")
