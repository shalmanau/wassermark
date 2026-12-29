"""S19. Create or read a matching game with a public demonstration seed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from wassermark.relation_payload import RelationGame, edges
from wassermark.relation_picnic import JointGame, choose


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action",required=True)
    write = commands.add_parser("write",help="emit only the exercise")
    read = commands.add_parser("read",help="read an exercise from a file or stdin as UTF-8")
    for command in (read,write):
        command.add_argument("--seed",type=int,required=True,help="public seed for replication only")
    write.add_argument("--theme",choices=("concert","picnic"),default="concert")
    write.add_argument("--animals",type=int,choices=(8,10),default=10)
    write.add_argument("--output",type=Path)
    value = write.add_mutually_exclusive_group(required=True)
    value.add_argument("--text",help="a nonempty UTF-8 string")
    value.add_argument("--hex",help="raw bytes in hexadecimal")
    value.add_argument("--number",type=int,help="unsigned integer, requires --bytes")
    value.add_argument("--presence",action="store_true",help="detect without carrying data")
    write.add_argument("--bytes",type=int,choices=range(1,9),help="integer width, big endian")
    read.add_argument("--input",type=Path)
    read.add_argument("--save-bytes",type=Path,help="create a new binary file on successful data recovery")
    read.add_argument("--join-lines",action="store_true",help="replace all whitespace runs with one space")
    read.add_argument("--joint",action="store_true",help="choose the theme from the text before decoding")
    read.add_argument("--soft",action="store_true",help="use the expanded search instead of strict correction")
    read.add_argument("--alpha",type=float,default=.001)
    read.add_argument("--certificate",action="store_true",
                      help="try a full word-edit certificate on a successful default concert read")
    return p


def message(args):
    if (args.bytes is None)!=(args.number is None):
        raise ValueError("use --number and --bytes together")
    if args.number is not None:
        return args.number.to_bytes(args.bytes,"big")
    if args.hex is not None:
        return bytes.fromhex(args.hex)
    return args.text


def scan(args):
    if not 0<args.alpha<1:
        raise ValueError("alpha must be between zero and one")
    if args.certificate and (args.soft or args.alpha!=.001 or args.joint):
        raise ValueError("word certification requires the default reader")
    text = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
    if args.join_lines:
        text = " ".join(text.split())
    game = JointGame(args.seed) if args.joint else RelationGame(args.seed)
    hit = game.decode(text,alpha=args.alpha,soft=args.soft)
    row = dict(detected=hit.detected,reason=hit.reason,p=hit.p,animals=hit.animals,
               theme=choose(text)[0] if args.joint else "concert",
               bits=hit.bits if hit.detected else None,number=hit.value,
               data_hex=None if hit.data is None else hit.data.hex(),data_utf8=hit.utf8)
    if args.certificate and hit.detected:
        from .word_check import certify
        graph = edges(game.assignment(hit.data,animals=hit.animals))
        expected = dict(seed=args.seed,id=0,data=hit.data,animals=hit.animals,graph=graph)
        row["one_word"] = certify(text,expected)
    if args.save_bytes and hit.data is not None:
        with args.save_bytes.open("xb") as file:
            file.write(hit.data)
    return row


def main(argv=None):
    cmd = parser()
    args = cmd.parse_args(argv)
    try:
        if args.action=="write":
            text = JointGame(args.seed).encode(message(args),animals=args.animals,theme=args.theme)
            if args.output:
                with args.output.open("x",encoding="utf-8") as file:
                    print(text,file=file)
            else:
                print(text)
        else:
            print(json.dumps(scan(args),ensure_ascii=False,indent=2))
    except (ValueError,OverflowError,OSError) as exc:
        cmd.error(str(exc))


if __name__=="__main__":
    main()
