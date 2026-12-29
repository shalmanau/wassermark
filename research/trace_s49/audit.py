"""S49. Reproduce every raw decision, then measure opportunity on visible slots."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from tokenizers import Tokenizer

from wassermark.projected_race import ProjectedRace
from wassermark.projector import QwenProjector
from wassermark.wordcode import words
from .blind import FILES, HERE, read
from .steps import LIMIT, TOP, TEMP, steps

BASE = HERE.parents[1]
SPECS = json.loads((BASE/'src/wassermark/qwen25.json').read_bytes())
MODELS = {'ar4':'Qwen3-4B-Instruct-2507', 'ar':'Qwen2.5-7B-Instruct', 'fast':'Fast_dLLM_v2_7B'}
SPECS[MODELS['ar4']] = json.loads((HERE.parent/'rewriter4/source.json').read_bytes())
COMMITS = {'ar4':'8f7ec73','paired':'004963b'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, note):
    if not ok:
        raise ValueError(note)


def verify_source(manifest, stage, commit):
    spec = json.loads((HERE/(stage+'.json')).read_bytes())
    require(set(manifest) == {spec['entry'],*spec['files'],'questions.jsonl'}, 'source set')
    for path, expected in manifest.items():
        name = 'research/trace_s49/questions.jsonl' if path=='questions.jsonl' else path
        content = (BASE/name).read_bytes()
        if digest(content) != expected:
            # S49-ar4 preceded a paired-only change. Require the exact historical blob.
            content = subprocess.check_output(['git','show',commit+':'+name],cwd=BASE)
        require(digest(content)==expected, f'unexpected source {name}')


def tokenizer(folder, family):
    name = MODELS[family]
    path = folder / name / 'tokenizer.json'
    require(digest(path.read_bytes())==SPECS[name]['files']['tokenizer.json'], 'tokenizer mismatch')
    return Tokenizer.from_file(str(path))


def check_text(tok, row, job):
    # Literal single-turn template used by both GPU jobs. No download or model imports.
    chat = (f"<|im_start|>system\n{job['system']}<|im_end|>\n"
            f"<|im_start|>user\n{job['prompt']}<|im_end|>\n<|im_start|>assistant\n")
    require(row['prompt_tokens']==len(tok.encode(chat,add_special_tokens=False).ids), 'prompt length')
    require(row['seed']==job['seed'] and row['id']==job['id'], 'unexpected pairing')
    expected = row['model'] + '-' + job['id'] + '.npz'
    require(row['file']==expected, 'wrong trace file')
    text = tok.decode(row['ids'],skip_special_tokens=False).strip()
    require(row['partial'] is text.endswith('\ufffd') and row['text']==text.rstrip('\ufffd'), 'wrong output')
    require('\ufffd' not in row['text'] and (not row['partial'] or row['capped']), 'invalid Unicode')


def verify_rows(data,item):
    records = list(steps(data, item, include_tail=True))
    raw = data['logits'].astype(float)
    expected_mass = np.exp(raw-raw[:, :1]).sum(1)*data['confidence']
    require(np.allclose(expected_mass,data['top_mass'],rtol=1.e-5,atol=1.e-7), 'top mass mismatch')
    require(all(float(c) >= .9-1.e-5 or r.ready for r,c in zip(records,data['confidence'],strict=True)),
            'unforced Fast slot below threshold')
    return records


def entropy(w):
    """Pr(group is eligible) times conditional entropy of the eligible outputs."""
    w = np.asarray(w,dtype=float)
    w = w[w>0]
    return -float(np.dot(w,np.log2(w/w.sum()))) if len(w)>1 else 0.


def opportunities(project, item, records):
    result = Counter()
    race = project.race
    final = race.ids(item['text'])
    for s in records:
        if not s.visible:
            continue
        raw = entropy(s.prob)
        result['raw_bits'] += raw
        result['raw_rows'] += int(raw>=.1)
        if not s.ready:
            result['closed_bits'] += raw
            result['closed'] += 1
            continue
        address, codes = project(s.prefix, s.options)
        groups = Counter()
        for code, p in zip(codes, s.prob, strict=True):
            if code is not None:
                groups[code] += p
        bits = entropy(list(groups.values()))
        result['lex_bits'] += bits
        result['lex_rows'] += int(bits>=.1)
        result['lex_nonempty'] += int(len(groups)>1)
        result['open'] += 1
        chosen = codes[s.selected]
        result['offered'] += int(chosen is not None)
        result['aligned'] += int(chosen is not None and address<len(final) and final[address]==chosen)
    for name in ('raw_bits','closed_bits','lex_bits','closed','lex_rows','open','offered','aligned'):
        result.setdefault(name,0)
    return dict(result,words=len(words(item['text'])), canonical_tokens=len(final),
                tokens=item['tokens'], decisions=item['decisions'], forwards=item['forwards'],
                capped=item['capped'], partial=item['partial'])


def inspect(root, stage, models, commit=None, *, preliminary=False):
    workload = HERE/'questions.jsonl'
    meta = json.loads((root/'run.json').read_bytes())
    manifest_path = root/'source_manifest.json'
    if not manifest_path.exists():
        manifest_path = root.parent/'source_manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    verify_source(manifest,stage,commit or COMMITS[stage])
    require(meta['data']==digest(workload.read_bytes()),'wrong questions')
    require(meta['experiment']==('S49' if stage=='ar4' else 'S49-paired'), 'wrong run')
    require(meta['transformers']=='4.57.6' and meta.get('k',meta.get('top'))==TOP and
            meta.get('temperature',meta.get('temp'))==TEMP, 'wrong configuration')
    jobs = read(workload)
    result = {}
    files = {'source_manifest.json':digest(manifest_path.read_bytes()),
             'run.json':digest((root/'run.json').read_bytes())}
    if stage=='paired':
        jobs = [r for r in jobs if r['lang']=='en' and r['style']=='existing']
    for stem in FILES[stage]:
        family = 'ar4' if stage=='ar4' else stem
        tok = tokenizer(models,family)
        projector = QwenProjector(ProjectedRace(tok,bytes(32)))
        require(meta['limit']==LIMIT[family], 'wrong cap')
        if family=='ar4':
            require(meta['revision']==SPECS[MODELS[family]]['revision'], 'wrong revision')
            require(len(meta['padding_check'])==2 and max(x['top_error'] for x in meta['padding_check'])<=1.,
                    'padding check')
        else:
            require(meta['models'][family]['n']==len(jobs), 'missing run')
        source = root/(stem+'.jsonl')
        files[source.name] = digest(source.read_bytes())
        items = read(source)
        require(len(jobs)==len(items), 'incomplete output')
        for job,row in zip(jobs,items,strict=True):
            require(row['model']==family, 'wrong model')
            check_text(tok,row,job)
            path = root/row['file']
            files[path.name] = digest(path.read_bytes())
            with np.load(path,allow_pickle=False) as data:
                records = verify_rows(data,row)
            if not preliminary:
                info = opportunities(projector,row,records)
                result[path.stem] = dict(info,model=family,lang=job['lang'],style=job['style'])
            else:
                result[path.stem] = dict(decisions=len(records))
    require({p.name for p in root.glob('*.npz')}==set(k for k in files if k.endswith('.npz')), 'unassigned trace')
    return dict(files=files,rows=result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=FILES)
    cli.add_argument('root',type=Path)
    cli.add_argument('models',type=Path)
    cli.add_argument('--commit')
    cli.add_argument('--quick', action='store_true')
    args = cli.parse_args()
    packet = inspect(args.root,args.stage,args.models,args.commit,preliminary=args.quick)
    rows = packet['rows']
    print('validated',len(rows),'answers,',sum(x['decisions'] for x in rows.values()),'decisions')
    if not args.quick:
        (HERE/('audit_'+args.stage+'.json')).write_text(
            json.dumps(packet,sort_keys=True,allow_nan=False,indent=2)+'\n')
