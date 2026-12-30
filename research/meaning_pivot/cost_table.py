"""Per-article cumulative cold translation time, excluding lookup and startup."""
import argparse
import csv
import json
from pathlib import Path
import sys

from .data import PROJECT


def summarize(article):
    cpu=wall=0
    for depth,stage in sorted(article['stages'].items(),key=lambda x:int(x[0])):
        cpu+=stage['step']['cpu_seconds']
        wall+=stage['step']['seconds']
        yield dict(id=article['id'],depth=depth,t=stage['sizes']['t'],u=stage['sizes']['u'],
                   cumulative_cpu=round(cpu,4),cumulative_wall=round(wall,4),
                   lookup_cpu=stage['lookup']['cpu_seconds'],lookup_wall=stage['lookup']['seconds'],
                   comparable=sum(stage['comparable'].values()),changed=sum(stage['changed'].values()),
                   reachable=stage['reachable'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path,nargs='?',default=PROJECT/'index_cost.json')
    args=parser.parse_args()
    data=json.loads(args.report.read_text())
    rows=[row for article in data['articles'] for row in summarize(article)]
    out=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)


if __name__=='__main__':
    main()
