"""Read or write a number in an ordinary Russian explanation using S7.

No key file means the public demonstration seed 2039. Never use public
demonstration material for authentication or for protecting secret data.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import secrets
import sys

import numpy as np

from research.word_payload.pilot import source
from wassermark.word_payload import Pair, WordPayload


def _reader(a):
    if a.key_file is None:
        key = np.random.default_rng([72819, a.demo_seed]).bytes(39)
    else:
        if a.key_file.stat().st_mode & 0o077:
            raise PermissionError('Restrict the private research key file to 0600')
        key = a.key_file.read_bytes()
        if len(key)!=39:
            raise ValueError('Expected 39 bytes from this utility')
    return WordPayload(key[:37] if a.protection=='one' else key,
                       protection=a.protection,alpha=a.alpha)


def _parts(file):
    if file is None:
        return [v for sentence in source() for v in sentence]
    data=json.loads(file.read_text())
    if not isinstance(data,list) or not data:
        raise ValueError('Use a flat JSON list of strings and pairs')
    result=[]
    for p in data:
        if isinstance(p,str):
            result.append(p)
        elif isinstance(p,list) and len(p)==2:
            result.append(Pair(*p))
        else:
            raise ValueError('Each choice must consist of exactly two strings')
    return result


def main(args=None):
    cmd=argparse.ArgumentParser(description=__doc__)
    sub=cmd.add_subparsers(dest='action',required=True)
    key=sub.add_parser('keygen',help='write a new experimental key without overwriting existing files')
    key.add_argument('path',type=Path)
    for action in ('encode','decode'):
        parser=sub.add_parser(action)
        g=parser.add_mutually_exclusive_group()
        g.add_argument('--key-file',type=Path)
        g.add_argument('--demo-seed',type=int,default=2039)
        parser.add_argument('--protection',choices=['one','guard','two'],default='two')
        parser.add_argument('--alpha',type=float,choices=[.01,.001],default=.001)
        if action=='encode':
            parser.add_argument('--input',type=Path,help='custom flat JSON list, otherwise use sky.json')
            parser.add_argument('--value',type=int,help='omit to send only the presence marker')
            parser.add_argument('--bits',type=int,choices=[8,16],help='keep leading zeroes for small numbers')
        else:
            parser.add_argument('input',nargs='?',default='-',help='UTF-8 text file, default stdin')
    a=cmd.parse_args(args)
    try:
        if a.action=='keygen':
            with os.fdopen(os.open(a.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
                f.write(secrets.token_bytes(39))
            return
        reader=_reader(a)
        if a.action=='encode':
            answer=reader.encode(_parts(a.input),a.value,bits=a.bits)
            if answer is None:
                cmd.error('Not enough independent alternatives for this message. No text emitted.')
            print(answer.text)
        else:
            text=sys.stdin.read() if a.input=='-' else Path(a.input).read_text(encoding='utf-8')
            hit=reader.decode(text)
            binary=f'{hit.value:0{hit.bits}b}' if hit.detected and hit.bits else None
            print(json.dumps({**asdict(hit),'binary':binary},ensure_ascii=False))
    except (OSError,ValueError,TypeError) as exc:
        cmd.error(str(exc))


if __name__=='__main__':
    main()
