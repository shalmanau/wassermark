"""Small offline demonstration. One nonempty, unnumbered phrase per line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from wassermark.wide_list import WideList, semantic_ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("encode", "decode"))
    parser.add_argument("input", help="UTF-8 file or - for stdin")
    parser.add_argument("--key", required=True, type=int, help="integer lab seed")
    parser.add_argument("--bits", type=int, choices=(0, 8, 16))
    parser.add_argument("--value", type=int, help="decimal integer, default marker only")
    parser.add_argument("--alpha", type=float, default=.01)
    parser.add_argument("--exact-only", action="store_true", help="disable approximate reading")
    parser.add_argument("--allow-drops", action="store_true",
                        help="replace the default reading rule with the S4d deletion-aware rule")
    parser.add_argument("--model", type=Path, help="optional frozen MiniLM directory, both ends")
    parser.add_argument("--axis", choices=("de", "ru"),
                        help="fixed multilingual ranking axis with --model, both ends")
    args = parser.parse_args()
    if args.action == "decode" and (args.value is not None or args.bits is not None):
        parser.error("the reader infers the value and width")
    if args.axis and args.model is None:
        parser.error("--axis requires --model")
    if args.action == "encode" and (args.allow_drops or args.exact_only):
        parser.error("--allow-drops and --exact-only are reader options")
    try:
        text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        items = text.splitlines()
        ranker = None
        if args.model is not None:
            from wassermark.minilm import MiniLM
            model = MiniLM(args.model)
            if args.axis:
                import numpy as np
                axes = json.loads(Path(__file__).with_name("axes.json").read_text(encoding="utf-8"))
                direction = np.asarray(axes[args.axis]["axis"], dtype=np.float64)

                def ranker(value):
                    return float(np.dot(model.encode(value), direction))
            else:
                ranker = semantic_ranker(model, args.key)
        channel = WideList(args.key, ranker)
        if args.action == "encode":
            print("\n".join(channel.encode(items, args.value, args.bits)))
        else:
            read = channel.decode_edits if args.allow_drops else channel.decode
            hit = read(items, alpha=args.alpha, soft=not args.exact_only)
            code = None if not hit.bits else format(hit.value, f"0{hit.bits}b")
            print(json.dumps({"detected": hit.detected, "p": hit.p, "value": hit.value,
                              "bits": hit.bits, "binary": code, "reason": hit.reason}))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
