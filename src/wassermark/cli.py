"""Local demonstration for unordered educational cards. See README for the null."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .cards import CardMarker, PROFILES, encode, texts, write_key
from .minilm import MiniLM, fetch_model

DEFAULT_MODEL=Path.home()/'.cache/wassermark/minilm'


def parse(argv=None):
    cmd=argparse.ArgumentParser(prog='wassermark',description=__doc__)
    sub=cmd.add_subparsers(dest='command',required=True)
    key=sub.add_parser('keygen',help='create a new private research key file, mode 0600')
    key.add_argument('path',type=Path)
    key.add_argument('--slots',type=int,help='fixed length for ma1 or iid only (default 12)')
    key.add_argument('--profile',choices=PROFILES,default='ma1',help='u6 and r6 do not need the original length')
    get=sub.add_parser('fetch-model',help='download and verify the two pinned encoder files')
    get.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    for name in ('mark','detect'):
        action=sub.add_parser(name,help='permute a JSON list' if name=='mark' else 'test an observed JSON list')
        sign=action.add_mutually_exclusive_group(required=True)
        sign.add_argument('--key',type=Path)
        sign.add_argument('--demo-key',action='store_true',help='public seed 2027, 12 slots, MA(1)')
        sign.add_argument('--demo-relative',action='store_true',help='public seed 2027, length-free U6')
        action.add_argument('input',help='JSON file or - for stdin')
        action.add_argument('--model',type=Path,default=DEFAULT_MODEL)
        action.add_argument('--out',type=Path,help='new JSON file, default stdout')
        if name=='detect':
            action.add_argument('--alpha',type=float,choices=(.01,.001),default=.01)
    return cmd.parse_args(argv)


def main(argv=None):
    args=parse(argv)
    try:
        if args.command=='fetch-model':
            fetch_model(args.model)
            print('Verified',args.model)
            return 0
        if args.command=='keygen':
            write_key(args.path,args.slots,args.profile)
            return 0
        raw=sys.stdin.read() if args.input=='-' else Path(args.input).read_text(encoding='utf-8')
        items=json.loads(raw)
        texts(items)
        if args.demo_relative:
            marker=CardMarker.demo(profile='u6')
        else:
            marker=CardMarker.demo() if args.demo_key else CardMarker.load(args.key)
        if args.command=='mark' and not marker.relative and len(items)!=len(marker.key):
            raise ValueError('list length and number of slots differ')
        if not args.model.is_dir():
            raise ValueError('model missing, first run wassermark fetch-model')
        vectors=encode(items,MiniLM(args.model))
        if args.command=='mark':
            order=marker.order(vectors)
            if order is None:
                raise ValueError('abstained, no unique reliable ordering for these items')
            result=[items[i] for i in order]
        else:
            report=marker.detect(vectors)
            result=asdict(report)
            result.update(alpha=args.alpha,signal=report.valid and report.pvalue<=args.alpha,
                          demo_key=args.demo_key or args.demo_relative,
                          assumption='One fixed test. Input independent of the random key under the null.')
        output=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
        if args.out:
            with args.out.open('x',encoding='utf-8') as fp:
                fp.write(output+'\n')
        else:
            print(output)
        return 0
    except (OSError,ValueError,TypeError,KeyError,RuntimeError) as err:
        print('wassermark:',err,file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
