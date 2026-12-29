"""S24-G. One untouched draft per question and architecture."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from research.grounded_prose.generate import digest,evaluate


if __name__=="__main__":
    inp,directory,out = map(Path,sys.argv[1:4])
    if digest(inp)!=sys.argv[4]:
        raise ValueError("unexpected workload")
    jobs = [json.loads(row) for row in inp.read_text().splitlines()]
    if [job["source"] for job in jobs]!=[f"s24/{i+1:02d}" for i in range(12)]:
        raise ValueError("expected twelve distinct prompts in the registered order")
    if any(row["arm"]!="plain" or row["channel"]!="plain" or row["bits"] for row in jobs):
        raise ValueError("source generation must be unmarked")
    evaluate(jobs,directory,out,digest_data=digest(inp),limit=416,temp=.55,experiment="S24-G")
