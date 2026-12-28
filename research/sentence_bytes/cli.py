"""Write 1 to 8 UTF-8 bytes, binary data, a number, or a marker to an editable text.

Only the text is transmitted. Select one profile and one key at both ends.
The public demo seed offers no secrecy or authentication.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

import numpy as np

from research.sentence_payload.cli import _parts
from wassermark.sentence_bytes import KEY_BYTES, SentenceBytes


def _reader(a):
    if a.key_file is None:
        key = np.random.default_rng([72819,a.demo_seed]).bytes(KEY_BYTES)
    else:
        if a.key_file.stat().st_mode & 0o077:
            raise PermissionError("use a 0600 research key file")
        key = a.key_file.read_bytes()
    return SentenceBytes(key,sync=a.sync,alpha=a.alpha)


def _reply(hit):
    has_data = bool(hit.data)
    return dict(detected=hit.detected,reason=hit.reason,p=hit.p,bits=hit.bits,
                value=str(hit.value) if has_data else None,
                hex=hit.data.hex() if has_data else None,
                binary=format(hit.value,f"0{hit.bits}b") if has_data else None,
                utf8=hit.utf8)


def main(args=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="action",required=True)
    gen = sub.add_parser("keygen",help="write a fresh 44-byte key once")
    gen.add_argument("path",type=Path)
    for action in ("encode","decode"):
        parser = sub.add_parser(action)
        g = parser.add_mutually_exclusive_group()
        g.add_argument("--key-file",type=Path)
        g.add_argument("--demo-seed",type=int,default=2039,help="public seed, default 2039")
        parser.add_argument("--alpha",type=float,choices=(.001,.01),default=.001)
        parser.add_argument("--sync",action="store_true",help="certify one insertion, deletion or substitution")
        if action == "encode":
            parser.add_argument("--input",type=Path,help="editable JSON sentence rows, default sky.json")
            data = parser.add_mutually_exclusive_group()
            data.add_argument("--value",type=int,help="unsigned integer, default marker only")
            data.add_argument("--text",help="message, at most eight UTF-8 bytes")
            data.add_argument("--hex",help="1 to 8 arbitrary bytes in hexadecimal")
            parser.add_argument("--bits",type=int,choices=(8,16,32,64),help="integer width")
            parser.add_argument("--report",action="store_true",help="write statistics to stderr")
        else:
            parser.add_argument("input",nargs="?",default="-",help="received UTF-8 file or stdin")
    a = cmd.parse_args(args)
    try:
        if a.action == "keygen":
            mode = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            with os.fdopen(os.open(a.path,mode,0o600),"wb") as stream:
                stream.write(secrets.token_bytes(KEY_BYTES))
            return
        r = _reader(a)
        if a.action == "decode":
            text = sys.stdin.read() if a.input == "-" else Path(a.input).read_text(encoding="utf-8")
            print(json.dumps(_reply(r.decode(text)),ensure_ascii=False))
            return
        value = a.value
        if a.text is not None:
            value = a.text
        if a.hex is not None:
            value = bytes.fromhex(a.hex)
        p = r.prepare(_parts(a.input))
        out = p.encode(value,bits=a.bits)
        if out is None:
            if p.solve(value,bits=a.bits) is None:
                cmd.error("this message is unreachable in the supplied text")
            cmd.error("no candidate met the minimum length and correction conditions")
        if a.report:
            h = r.decode(out.text)
            meta = dict(sentences=p.n,rank=out.rank,width=out.required,
                        changed_fragments=len(out.changed),attempts=out.attempts,
                        profile="B" if a.sync else "A",bits=h.bits,p=h.p)
            print(json.dumps(meta,ensure_ascii=False),file=sys.stderr)
        print(out.text)
    except (OSError,ValueError,TypeError) as exc:
        cmd.error(str(exc))


if __name__ == "__main__":
    main()
