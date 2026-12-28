"""One interruption: freeze a verified R2-7 prefix and join only the missing suffix."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from tokenizers import Tokenizer

from research.qwen7.pilot import ARMS, LIMIT, input_rows, remaining, resume_counts
from research.qwen7.records import _record, FAMILIES, load
from research.walsh_clock.answers import check, digest, TOKENIZER
from research.walsh_clock.r2s import FROZEN, SYSTEM, KEYS

PROFILE = dict(arms=list(ARMS), limit=LIMIT, system=SYSTEM, data=FROZEN, keys=list(KEYS),
               temp=.85, top=64, threshold=.90, subblock=8, dtype='float16', device='cuda',
               transformers='4.57.6')


def read_prefix(path):
    """Preserve valid complete rows. Only an unparseable final fragment may be ignored."""
    if not path.exists():
        return [],b'',0
    data = path.read_bytes()
    pieces = data.splitlines(keepends=True)
    records, accepted = [],b''
    for i,chunk in enumerate(pieces):
        try:
            row = json.loads(chunk)
        except (json.JSONDecodeError,UnicodeDecodeError):
            if i+1==len(pieces) and not chunk.endswith(b'\n'):
                return records,accepted,len(chunk)
            raise ValueError('Damaged complete row') from None
        check(isinstance(row,dict),'Expected a row object')
        records.append(row)
        accepted += chunk if chunk.endswith(b'\n') else chunk+b'\n'
    return records,accepted,0


def read_run(folder):
    m = json.loads((folder/'run.json').read_text())
    check(all(m.get(k)==v for k,v in PROFILE.items()), 'Different R2-7 profile')
    return m


def audit(folder,tok,questions,skip=None):
    state = read_run(folder)
    if skip is None:
        check('resume' not in state, 'Expected the original R2-7 run')
        skip = {k:0 for k in FAMILIES}
    manifest = dict(data=FROZEN, metadata=digest(folder/'run.json'), completed={}, sha256={},
                    incomplete_bytes={})
    blocks = {}
    for family in FAMILIES:
        records, block, discard = read_prefix(folder/(family+'.jsonl'))
        spec = state['models'].get(family,{})
        n = len(records)
        check(n+skip[family]<=30 and spec.get('n',0) in (n-1,n),
              'Row count inconsistent with checkpoint')
        expected = list(remaining(questions,skip[family]))[:n]
        for (i,q,arm),r in zip(expected,records,strict=True):
            _record(tok,r,q,i,arm,family,LIMIT)
        manifest['sha256'][family] = hashlib.sha256(block).hexdigest()
        manifest['incomplete_bytes'][family] = discard
        manifest['completed'][family] = n
        blocks[family] = block
    return state,manifest,blocks


def merge_meta(first,last,manifest,blocks):
    """Keep preparation, releases, peaks and elapsed time specific to each session."""
    check(last.get('resume')==manifest,'Different prior checkpoint')
    counts = resume_counts(manifest)
    meta = deepcopy(first)
    meta['sessions'] = [first,last]
    meta['recovery'] = dict(manifest=manifest, released_unknown=[])
    # Combining wall time would obscure the gap and the unrecorded crash interval.
    meta.pop('elapsed_s',None)
    meta.pop('initial',None)
    for family in FAMILIES:
        prev, cur = first['models'].get(family,{}),last['models'].get(family,{})
        check(cur.get('n',0)==30-counts[family],'Partial resumed output')
        if counts[family] and cur:
            for field in ('revision','weights','tensors','name','widths','cache'):
                if field in prev:
                    check(cur[field]==prev[field], 'Unequal placement or model')
        entry = deepcopy(cur if cur else prev)
        if 'cleared' not in entry:
            check(not cur and counts[family]==30, 'Incomplete resumed release')
            meta['recovery']['released_unknown'].append(family)
        entry['n'] = 30
        entry['forwards'] = sum(json.loads(r)['forwards'] for r in blocks[family].splitlines())
        for field in ('fetch_s','load_s','warm_s','devices','warm_devices','prepared','peak_kib'):
            entry.pop(field,None)
        # One pair of maxima per recorded session. No implied reading of an unlogged peak.
        entry['devices'] = [{'peak':max((part['devices'][i]['peak'] for part in (prev,cur)
                                       if 'devices' in part),default=None)} for i in range(2)]
        entry['partial_telemetry'] = prev.get('n',0)!=counts[family]
        meta['models'][family] = entry
    return meta


def release_only(initial, manifest, blocks):
    check(manifest['completed']=={'ar':30,'fast':30} and
          not any(manifest['incomplete_bytes'].values()), 'Not all 60 answers were saved')
    meta=deepcopy(initial)
    meta['sessions']=[initial]
    meta['recovery']=dict(manifest=manifest,released_unknown=[])
    for family in FAMILIES:
        entry=meta['models'][family]
        if 'cleared' not in entry:
            meta['recovery']['released_unknown'].append(family)
        entry['partial_telemetry']=entry.get('n')!=30
        entry['n']=30
        entry['forwards']=sum(json.loads(r)['forwards'] for r in blocks[family].splitlines())
    return meta


def run(tokenizer,data,first,out,*,suffix=None,finish=False):
    check(digest(tokenizer)==TOKENIZER and not out.exists(), 'Different tokenizer or occupied output')
    tok = Tokenizer.from_file(str(tokenizer))
    questions = input_rows(data)
    initial, manifest, prefix = audit(first,tok,questions)
    if finish:
        check(suffix is None, 'No new session needed')
        combined = prefix
        result = release_only(initial,manifest,prefix)
    else:
        skip = resume_counts(manifest)
        if suffix is None:
            out.write_text(json.dumps(manifest,indent=2)+'\n')
            print('Verified prior answers:',sum(skip.values()))
            return
        rest, meta, blocks = audit(suffix,tok,questions,skip)
        check(all(not x for x in meta['incomplete_bytes'].values()),'Truncated recovery run')
        combined = {k:prefix[k]+blocks[k] for k in FAMILIES}
        result = merge_meta(initial,rest,manifest,combined)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest=Path(temp)/'merged'
        dest.mkdir()
        (dest/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        for family in FAMILIES:
            (dest/(family+'.jsonl')).write_bytes(combined[family])
        load(tokenizer,data,dest)
        dest.rename(out)
    print('Reconciled all 60 answers, session timings retained separately')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer','data','first','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--suffix',type=Path)
    p.add_argument('--finish',action='store_true')
    run(**vars(p.parse_args()))
