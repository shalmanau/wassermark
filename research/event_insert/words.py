"""Finite case audit on the renderer/parser boundary, independent of EventCode."""
from collections import Counter
import json
from pathlib import Path

from wassermark import event_extra as lex, event_text as parser
from wassermark.entities import normalize


JOIN_TOKENS = "and while whereas but а и тогда как в то время зато".split()


def inspect_alphabet():
    lookup = lex.aliases()
    assert len(lookup) == 5178
    for token, (a, x) in lookup.items():
        assert token == normalize(token) and parser._WORD.fullmatch(token)
        assert not parser._JOIN.search(token) and token not in JOIN_TOKENS
        assert lex.extract(token) == (tuple(x if role == a else None for role in range(3)),)
    for a, entries in enumerate(lex.vocabulary()):
        for i, record in enumerate(entries):
            for field in ("en", "ru", "form"):
                word = normalize(record[field])
                assert parser._WORD.fullmatch(word) and lookup[word] == (a,i)
    return len(lookup)


def effect(row, text):
    got = lex.extract(text)
    if row is None:
        if not got:
            return "same"
        assert len(got) == 1 and sum(x is not None for x in got[0]) == 1
        return "singleton"
    assert len(got) == 1
    lost = sum(y is None for y in got[0])
    wrong = sum(y is not None and x != y for x,y in zip(row,got[0],strict=True))
    assert 2*wrong+lost <= 2
    return {(0,0):"same",(1,0):"substitution",(0,1):"one_loss",(0,2):"two_losses"}[wrong,lost]


def inspect_language(lang):
    # Four rotating verbs, a/an and copies of both original and extra IDs.
    events = ((0,1,3), (161,162,165), (121,130,161), (186,186,186))
    raw = lex.render(events, lang)
    assert lex.extract(raw) == events
    parts = [x for x in parser._SENTENCE.split(normalize(raw)) if x.strip()]
    assert len(parts) == len(events)+3
    labels = [None,*events,None,None]
    totals = {"delete":Counter(), "replace":Counter(), "insert":Counter()}
    for part, row in zip(parts, labels, strict=True):
        tokens = parser._WORD.findall(part)
        neutral = [w for w in tokens if w not in lex.aliases()]
        if row is not None:
            hits = [lex.aliases()[w] for w in tokens if w in lex.aliases()]
            assert hits == list(enumerate(row))
            assert not set(neutral).intersection(JOIN_TOKENS)
        else:
            assert len(neutral) == len(tokens)
        # Within a row one new hit either repeats its role's old ID or adds
        # a distinct one. The choice of any other ID has the same effect.
        representative = (0,0,0) if row is None else row
        other = tuple((x+1) % lex.Q for x in representative)
        aliases = [normalize(w) for group in lex.terms([representative,other], lang) for w in group]
        replacements = ["textsample",*JOIN_TOKENS,*aliases]
        assert all(w not in lex.aliases() for w in replacements[:-6])
        assert len(set(replacements)) == len(replacements)
        for i in range(len(tokens)+1):
            if i < len(tokens):
                totals["delete"][effect(row, " ".join(tokens[:i]+tokens[i+1:]))] += 1
            for w in replacements:
                if i < len(tokens) and w != tokens[i]:
                    t = " ".join(tokens[:i]+[w]+tokens[i+1:])
                    totals["replace"][effect(row, t)] += 1
                t = " ".join(tokens[:i]+[w]+tokens[i:])
                totals["insert"][effect(row, t)] += 1
    return {k:dict(v, trials=sum(v.values())) for k,v in totals.items()}


def run():
    data = {"aliases":inspect_alphabet(), **{l:inspect_language(l) for l in ("en","ru")}}
    Path(__file__).with_name("words.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)


if __name__ == "__main__":
    run()
