"""Send or recover a marker, one byte, or two bytes in an editable explanation.

The default sender checks all single-sentence replacements, insertions and
deletions before releasing the text. The receiver only needs a pre-agreed
profile and key. The public demo seed offers no secrecy or authentication.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from research.sentence_payload.cli import _parts
from .reader import Sync


def _reader(a):
    if a.key_file is None:
        secret = np.random.default_rng([72819, a.demo_seed]).bytes(39)[:38]
    else:
        if a.key_file.stat().st_mode & 0o077:
            raise PermissionError("use a 0600 research key file")
        secret = a.key_file.read_bytes()
    return Sync(secret, alpha=a.alpha, protection=a.protection)


def main(args=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="action",required=True)
    for action in ("encode","decode"):
        parser = sub.add_parser(action)
        g = parser.add_mutually_exclusive_group()
        g.add_argument("--key-file",type=Path,help="38 bytes from research.sentence_payload.cli keygen")
        g.add_argument("--demo-seed",type=int,default=2039,help="public demo, default 2039")
        parser.add_argument("--alpha",type=float,choices=[.01,.001],default=.001)
        parser.add_argument("--protection",choices=["one","two"],default="one")
        if action == "encode":
            parser.add_argument("--input",type=Path,help="editable JSON sentence rows, default sky.json")
            parser.add_argument("--value",type=int,help="omit to send only the presence marker")
            parser.add_argument("--bits",type=int,choices=[8,16],help="preserve leading zeroes")
            parser.add_argument("--limit",type=int,choices=range(1,33),default=32,metavar="1..32")
            parser.add_argument("--mixed",action="store_true",help="verify the S9c+ fixed mixture of free choices")
            parser.add_argument("--uncertified",action="store_true",help="skip exhaustive check, required for two")
            parser.add_argument("--report",action="store_true",help="print sender statistics on stderr")
        else:
            parser.add_argument("input",nargs="?",default="-",help="UTF-8 text file, default stdin")
    a = cmd.parse_args(args)
    try:
        if a.action == "encode" and a.protection == "two" and not a.uncertified:
            cmd.error("the certificate is for one sentence edit, use --uncertified for two")
        if a.action == "encode" and a.mixed and a.uncertified:
            cmd.error("--mixed is for certified encoding")
        reader = _reader(a)
        if a.action == "encode":
            rows = _parts(a.input)
            if a.uncertified:
                out = reader.encode(rows,a.value,bits=a.bits)
                meta = dict(certified=False,reason="unavailable" if out is None else "written")
            else:
                test = reader.certify(rows,a.value,bits=a.bits,limit=a.limit,mixed=a.mixed)
                out = test.written
                meta = dict(certified=out is not None,reason=test.reason,
                            attempts=test.attempts,observations=test.observations,
                            covered_per_message=64*len(rows)+33 if out is not None else 0)
            if out is None:
                cmd.error(f"no text released ({meta['reason']})")
            if a.report:
                meta.update(sentences=len(rows),changed_fragments=len(out.changed),
                            cost=out.cost,rank=out.rank,width=out.required)
                print(json.dumps(meta,ensure_ascii=False),file=sys.stderr)
            print(out.text)
        else:
            text = sys.stdin.read() if a.input == "-" else Path(a.input).read_text(encoding="utf-8")
            hit = reader.decode(text)
            binary = f"{hit.value:0{hit.bits}b}" if hit.detected and hit.bits else None
            print(json.dumps({**asdict(hit),"binary":binary},ensure_ascii=False))
    except (OSError,ValueError,TypeError) as exc:
        cmd.error(str(exc))


if __name__ == "__main__":
    main()
