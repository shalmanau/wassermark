"""Static prompt audit. Does not read answers, load a model or generate text."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path
import re

from tokenizers import Tokenizer
from wassermark.wordcode import words


HERE = Path(__file__).parent
SOURCE = HERE / 'fixture.json'
TOKENS = {
    'Qwen3-0.6B': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'Fast_dLLM_v2_1.5B': 'cb2105b66192c5a532e2a098dc899df86eca233b4faa48461211e4312c8b3568',
}
SYSTEM = ('Write one natural English paragraph for a school reader. The person is fictional. '
          'Use every fact in the notes, and add no other information. Do not write a list.')
ORDERS = {'chrono': (0,1,2), 'rotate': (1,2,0)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def subject(case,role,near):
    surname = case['name'].split()[1]
    if role=='fixed':
        return case['pronoun']
    return surname if (role=='risk') == near else case['pronoun']


def prompt(case,order,near):
    name = case['name']
    chunks = [f'What kind of work did {name} do, and how did it develop over time? '
              f'Throughout the notes, the subject pronoun "{case["pronoun"].lower()}" refers to {name}.',
              ' '.join(case['core'])]
    for p in ORDERS[order]:
        role,lead,detail = case['pairs'][p]
        chunks.append(f'{lead} {subject(case,role,near)} {detail}')
    return '\n\n'.join(chunks)


def chat(body,model):
    if model not in TOKENS:
        raise ValueError(model)
    suffix = '<think>\n\n</think>\n\n' if model=='Qwen3-0.6B' else ''
    return (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n'
            f'<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n'+suffix)


def windows(text):
    terms = words(text)
    return {tuple(terms[i:i+4]) for i in range(len(terms)-3)}


def validate_cases(cases):
    assignments = []
    for case in cases:
        assert len(case['core']) == 2 and len(case['pairs']) == 3
        assert case['pronoun'] in ('She','He')
        assignments.append(tuple(p[0] for p in case['pairs']))
        years = []
        for role,lead,detail in case['pairs']:
            years.append(int(re.match(r'In (\d{4}) ',lead).group(1)))
            assert lead.endswith('.') and detail.endswith('.') and windows(detail)
            assert (case['other'] in lead) == (role=='risk')
            assert role!='risk' or lead.endswith(case['other']+'.')
            assert not windows(detail) & windows(' '.join(case['core']))
            for left,_,other_detail in case['pairs']:
                if left!=role:
                    assert not windows(detail) & windows(other_detail)
        assert sorted(set(years)) == years
    assert sorted(assignments) == sorted(permutations(['safe','risk','fixed']))


def details(case):
    return {role:sentence for role,_,sentence in case['pairs']}


def no_verbatim_match(case,text):
    return not (windows(details(case)['risk']) & windows(text))


def audit(cases,tokenizer,model):
    rows = []
    for i,case in enumerate(cases,1):
        bag, lex = None,None
        for order in ORDERS:
            inputs = []
            hot = {}
            for near in (False,True):
                body = prompt(case,order,near)
                raw = chat(body,model)
                enc = tokenizer.encode(raw,add_special_tokens=False)
                assert tokenizer.decode(enc.ids,skip_special_tokens=False) == raw
                if bag is None:
                    bag,lex = Counter(enc.ids),Counter(words(body))
                assert Counter(enc.ids)==bag and Counter(words(body))==lex
                inputs.append(enc.ids)
                for role,lead,_ in case['pairs']:
                    if role!='fixed':
                        j = raw.index(lead)+len(lead)
                        location = [t for t,(a,b) in enumerate(enc.offsets) if a==j and b==j+1+len(subject(case,role,near))]
                        assert len(location)==1
                        pos = location[0]
                        assert hot.setdefault(role,pos)==pos
            diff = [p for p,(x,y) in enumerate(zip(*inputs,strict=True)) if x!=y]
            assert diff==sorted(hot.values()) and len(diff)==2
            n=len(inputs[0])
            rows.append(dict(topic=i,order=order,n=n,mod32=n%32,mod8=n%8,zero_based=hot,
                             variants=[digest(json.dumps(v).encode()) for v in inputs]))
    return rows


def main(root):
    cases = json.loads(SOURCE.read_bytes())
    validate_cases(cases)
    out = {'source':digest(SOURCE.read_bytes()),'tokenizer_sha256':TOKENS,'profiles':{}}
    for model,expected in TOKENS.items():
        path = root / model / 'tokenizer.json'
        if digest(path.read_bytes()) != expected:
            raise ValueError('unexpected tokenizer')
        rows = audit(cases,Tokenizer.from_file(str(path)),model)
        out['profiles'][model] = rows
        print(model,'range',min(r['n'] for r in rows),max(r['n'] for r in rows))
    (HERE/'audit.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('root',type=Path)
    main(args.parse_args().root)
