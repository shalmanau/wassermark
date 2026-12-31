"""Experimental local word-class projection for four-byte messages."""

from __future__ import annotations

from wassermark.meaning_text import _digest, _Profile, SEED, _pieces, apply
from wassermark.meaning_sparse import Projection
from wassermark.meaning_literal import literal
from wassermark.meaning_frame import serialize
from wassermark.meaning_boundary import columns
from wassermark.meaning_select import select, capacity
from wassermark.meaning_native import _risk


def make(types, *, shape=0):
    types = frozenset(types)

    def classify(word):
        if not word:
            return ""
        if word in types:
            return word
        if word.isnumeric():
            return "#"
        if len(word) >= 6:
            end = "-" + word[-3:]
            if end in types:
                return end
            start = word[:4] + "-"
            if start in types:
                return start
        if shape == 1:
            return "short" if len(word) < 4 else "*"
        if shape == 2:
            return "short" if len(word) < 4 else "long" if len(word) > 9 else "*"
        if shape == 3:
            return "ь" if word.endswith(("ь", "й", "я", "а", "ое")) else "*"
        return "*"

    return classify


class Skeleton(_Profile):
    def __init__(self, p, types, shape=0):
        super().__init__(p, True, SEED + b"/latent-classes/v1")
        self.classify = make(types, shape=shape)
        # Keep state local to a single input. Empty string denotes boundary.

    def _links(self, left, seq, right):
        prev = self.classify(left).encode()
        out = 0
        for word in (*seq, right):
            label = self.classify(word).encode()
            out ^= _digest(self.key, b"edge:" + prev + b"\0" + label)
            prev = label
        return out

    _symbol = Projection._symbol


def frame(message):
    extra = literal(message)
    if extra:
        return extra[0] << 1, extra[1] + 1
    value, size = serialize(message)
    return value << 14, size + 14


def try_record(profile, text, message, ops):
    raw, width = frame(message)
    mask = (1 << width) - 1
    opts, variants = columns(profile, ops, width)
    rate = capacity(opts)
    out = dict(cap=round(rate, 2), n=len(opts))
    if rate + 5 < width:
        return out
    target = (profile.value() ^ raw) & mask
    hits = select(opts, target, width)
    if not hits:
        return out
    picks = [variants[k] for k in hits]
    marked = apply(text, picks)
    out.update(cost=_risk(picks), chosen=len(hits), text=marked)
    return out


if __name__ == "__main__":
    from pathlib import Path
    import json
    from random import Random
    import statistics as stats
    import sys
    from wassermark.meaning_text import Edit, WORD_RE
    from wassermark.meaning_native import prepare
    from .learn import prune

    base = Path(sys.argv[1])
    folder = Path(sys.argv[2])
    profile = json.loads((base / "skeleton.json").read_bytes())
    for setup in (
        "sparse",
        "all",
        "len",
        "len2",
        "low",
        "mid",
        "high",
        "item",
        "strict",
        "midlength",
        "midsfx",
    ):
        types = prune(
            profile,
            **{
                "all": dict(threshold=0, support=1, prefix=True),
                "len": dict(threshold=0.08),
                "len2": dict(threshold=0.08),
                "low": dict(threshold=0.015),
                "mid": dict(threshold=0.08),
                "high": dict(threshold=0.2),
                "item": dict(threshold=0.08, suffix=False),
                "strict": dict(threshold=0.1, support=4, suffix=False),
                "midlength": dict(threshold=0.08, suffix=False),
                "midsfx": dict(threshold=0.05, prefix=True),
            }.get(setup, {}),
        )

        def signal(p):
            if setup == "sparse":
                return Projection(p, SEED)
            return Skeleton(p, types, shape={"len": 1, "len2": 2, "midlength": 1}.get(setup, 0))

        out = []
        for j, item in enumerate(map(json.loads, (base / "dev.jsonl").open())):
            t, did = item["text"], item["id"]
            edits = prepare(
                t,
                [
                    Edit(**e)
                    for v in json.loads((folder / (did + ".bank")).read_bytes()).values()
                    for e in v
                ],
            )
            message = Random(154000 + int(did)).randbytes(4).hex()
            p = signal(_pieces(t))
            result = try_record(p, t, message, edits)
            marked = result.pop("text", None)
            if marked:
                before = signal(_pieces(marked))
                value, nbits = frame(message)
                assert before.value() & ((1 << nbits) - 1) == value
                success = 0
                rng = Random(158004 + int(did))
                ws = list(WORD_RE.finditer(marked))
                indices = [k for k, m in enumerate(ws) if len(m[0]) > 3 and m[0].isalpha()]
                for q in rng.sample(indices, 12):
                    other = rng.choice([k for k in indices if ws[k][0].lower() != ws[q][0].lower()])
                    change = Edit(*ws[q].span(), ws[other][0])
                    delta = before.delta(change)
                    if delta and delta[2] & ((1 << nbits) - 1) == 0:
                        success += 1
                result["preserved"] = success
            out.append(result)
        hits = [r for r in out if "preserved" in r]
        print(
            setup,
            len(types),
            round(stats.median(r["cap"] for r in out), 2),
            len(hits),
            sum(r["preserved"] for r in hits),
            12 * len(hits),
            round(stats.median(r["cost"] for r in hits), 2) if hits else None,
            flush=True,
        )
        (base / ("skeleton-" + setup + ".json")).write_text(json.dumps(out))
