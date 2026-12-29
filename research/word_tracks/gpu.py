"""New race for exactly one arm. The same scheduler and projection for both modes."""
from collections import Counter
import json
from pathlib import Path
import sys
import research.grounded_prose.generate as driver
from wassermark.word_track_race import TrackRace

ordinary=driver.sampler


def sampler(r,tok,classes):
    if r["arm"]=="tracks":
        race=TrackRace(tok,driver.r2s.secret(r["key"]))
        return driver.r2s.base.Sampler(race,"local",r["seed"])
    return ordinary(r,tok,classes)


if __name__=="__main__":
    inp,directory,out=map(Path,sys.argv[1:4])
    if driver.digest(inp)!=sys.argv[4]:
        raise ValueError("Invalid input packet")
    jobs=[json.loads(line) for line in inp.read_text().splitlines()]
    assert len(jobs)==36 and Counter(r['arm'] for r in jobs)==dict(plain=12,local=12,tracks=12)
    driver.sampler=sampler
    driver.evaluate(jobs,directory,out,digest_data=driver.digest(inp),limit=320,temp=.75,experiment="S33-G")
