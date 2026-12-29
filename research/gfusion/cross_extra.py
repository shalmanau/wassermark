"""Independent R4 audit. Test all deletions for R5 as well as S5-L0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.gfusion import cross, cross_score as assess
from research.gfusion.scoring import digest, require,LEVELS
from research.ordinary_prose import evaluate as r4
from wassermark.combined import CombinedReader,CombinedKey
from wassermark.wordcode import words

HERE = Path(__file__).parent
REFERENCE = HERE.parent/'ordinary_prose/evaluation.json'
NEGATIVE = HERE.parent/'combined/negative.json'
SHA = ('3beda19b771caa9fff1b550bd9139578c231362bb7c603bb47b7f14867d87049',
       'fa856ed5f306135c63cc21b782ab6edd1c771db81ea7ee683d397360d6cd9690')


def concordance(primary,repeated):
    require(primary['quality']['strict']==repeated['strict'],'quality mismatch')
    comparisons = 0
    for level in map(str,LEVELS):
        direct = primary['levels'][level]
        received = repeated['tests']['S5/'+level]
        for tag,c in direct.items():
            r = received['natural' if tag=='editor' else tag]
            required = {'n':c['n'],'right':c.get('correct',0),'absent':c.get('refusal',0),
                        'false':c.get('false',0),
                        'wrong':c.get('wrong_width',0)+c.get('wrong_number',0),
                        'strict_right':c['strict_correct'],'kept':c['retained'],'can_keep':c['started']}
            require(all(r.get(k,0)==v for k,v in required.items()),'incompatible outcomes')
            comparisons += c['n']
    return comparisons


def normalized(row,rating):
    grade,edit = rating
    return dict(model='gfusion',arm=row['arm'],question=row['index'],key=row['key'],
                bits=row['bits'],value=row['payload'],text=row['text'],n=len(words(row['text'])),
                meta=dict(seconds=row['seconds']),grade=grade,natural=edit)


def run(folder,gfusion,qwen,ballots,primary,out):
    expected = json.loads(primary.read_text())
    _,rows,questions,tok = assess.load(folder,gfusion,qwen)
    grades,proof = assess.grades(ballots,rows)
    packets = assess.packet(rows,questions,ballots,check_only=True)
    require(expected['run_sha256']==digest(folder/'run.json') and expected['grades']==proof
            and expected['packets']==packets,'wrong input artifacts')
    require((digest(REFERENCE),digest(NEGATIVE))==SHA,'R4 or R5 results changed')
    readers = {k:CombinedReader(tok,CombinedKey.demo(k)) for k in cross.KEYS}
    checked,reads = 0,0
    groups = {}
    for profile in cross.PROFILES:
        by_arm = groups[profile] = {}
        for arm in cross.ARMS:
            keys = [(i,profile,arm) for i in range(6)]
            clean = [normalized(rows[k],grades[k]) for k in keys]
            records = [r4.results(r,readers[r['key']]) for r in clean]
            reads += sum(v['count'] for v in records)
            stats = by_arm[arm] = r4.aggregate(clean,records)
            checked += concordance(expected['groups'][profile][arm],stats)
            print(profile,arm,'ok',checked,reads,flush=True)
    result = dict(primary=digest(primary),r4=SHA[0],r5=SHA[1],comparisons=checked,
                  read_calls=reads,groups=groups)
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','gfusion','qwen','ballots','primary','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
