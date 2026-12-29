"""Public, deterministic surface planning. Operates on eight statements only.

The scorer is separate. This module has no access to the codebook or detector.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

BANK = Path(__file__).parents[1] / "evidence_s72/johnson.json"
BANK_SHA = "82be2c778d9555d136bbf24581b388eb4727bb34ae40519dbc04dedc529a2e99"
TOKENIZER_SHA = "cb2105b66192c5a532e2a098dc899df86eca233b4faa48461211e4312c8b3568"
if sha256(BANK.read_bytes()).hexdigest() != BANK_SHA:
    raise RuntimeError("The public statements changed")
DATA = json.loads(BANK.read_bytes())
INTRO, FLIGHTS = DATA["core"]
SOURCE = {-1: INTRO, 0: FLIGHTS, **{i: s for i, s in enumerate(DATA["extra"], 1)}}
ROLES = {s: i for i, s in SOURCE.items()}
# A maximal compatible run. Birth, family, education milestones, retirement,
# other people and awards are not merged across clusters.
TOPIC = ((5, 6, 7, 8, 9, 10, 11, 12), (13, 14, 15, 16, 17, 18),
         (19, 20, 22, 23, 24, 25, 26), (27, 28, 29, 30, 31),
         (32, 33, 34, 35))
# Explicit times at the front of a clause can accidentally scope over "and".
FRONTED = {4, 9, 13, 17}
HUMAN_RIVAL = {16, 39}


def wc(s):
    """Count ordinary words including dates, one per whitespace-delimited token."""
    return len(s.split())


def tokenizer(path):
    from tokenizers import Tokenizer
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Fast tokenizer mismatch")
    return Tokenizer.from_file(str(path))


def encode(tok, text):
    return tuple(tok.encode(text, add_special_tokens=False).ids)


def order(facts, literal=False):
    if len(facts) != 8 or len(set(facts)) != 8 or not {INTRO, FLIGHTS} <= set(facts):
        raise ValueError("Two main and six distinct supporting statements required")
    try:
        extra = sorted(ROLES[s] for s in facts if s not in (INTRO, FLIGHTS))
    except KeyError as e:
        raise ValueError("Unknown statement") from e
    if literal:
        return (-1, 0, *extra)
    return (-1, *(i for i in extra if i <= 26), 0, *(i for i in extra if i > 26))


def ordinary(facts, literal=False):
    return " ".join(SOURCE[i] for i in order(facts, literal))


def can_join(left, right):
    a, b = SOURCE[left], SOURCE[right]
    return (any(left in topic and right in topic for topic in TOPIC)
            and left not in FRONTED | HUMAN_RIVAL
            and right not in FRONTED
            and b.startswith(("She ", "Johnson "))
            and not b.startswith(("She also ", "She and "))
            and " also " not in a and " and " not in a
            and wc(a) + wc(b) + 1 <= 38)


@dataclass(frozen=True)
class Junction:
    """The invariant body omits its final full stop, emitted by the next slot."""
    identity: int
    original: str
    choices: tuple[str, ...]
    body: str
    locked: bool = False

    def opener(self, choice):
        return (choice + self.body).lstrip("., ").split(maxsplit=1)[0]


def junction(left, right, tok=None):
    old = SOURCE[right][:-1]
    match = re.match(r"^(She|Johnson)\b", old)
    must_name = left in HUMAN_RIVAL or (right == 0 and left != -1)
    if match:
        orig = match.group()
        body = old[len(orig):]
        if can_join(left, right):
            choices = (". She also", ". Johnson also", ", and she", ", and Johnson")
        else:
            choices = (". She", ". Johnson")
        if must_name:
            choices = tuple(c for c in choices if "Johnson" in c)
    elif left in HUMAN_RIVAL and old.startswith("Her "):
        orig, body, choices = "Her", old[3:], (". Johnson's",)
    elif left in HUMAN_RIVAL:
        # A competing subject and a non-initial anaphor require an explicit name.
        m = re.search(r"\b(she|her)\b", old)
        if m is None:
            orig, body, choices = "", " " + old, (".",)
        else:
            orig, body = old[:m.end()], old[m.end():]
            oldgen = m.group() == "her" and not old[m.end():].startswith((" in ", " with "))
            choices = (". " + old[:m.start()] + ("Johnson's" if oldgen else "Johnson"),)
    else:
        orig, body, choices = "", " " + old, (".",)
    if not orig:
        orig = ""
    if tok is not None and len({len(encode(tok, c)) for c in choices}) > 1:
        return Junction(right, orig, choices[:1], body, True)
    return Junction(right, orig, choices, body)


def make(facts, tok=None):
    seq = order(facts)
    return tuple(junction(a, b, tok) for a, b in zip(seq, seq[1:]))


def select(slots, logits=None):
    """Best path in an acyclic automaton. No fully formed alternatives are ranked."""
    if logits is not None and len(logits) != len(slots):
        raise ValueError("Missing or surplus scores")
    states = {(False, "Katherine"): (0., ())}
    for i, slot in enumerate(slots):
        out = {}
        if logits is not None and len(logits[i]) != len(slot.choices):
            raise ValueError("Score width mismatch")
        for (pair, previous), (value, path) in states.items():
            for j, choice in enumerate(slot.choices):
                combine = choice.startswith(",")
                if pair and combine:
                    continue
                opener = slot.opener(choice)
                reward = (2 * combine - (3 * (opener == previous) if not combine else 0)
                          - int("Johnson" in choice))
                total = value + (reward if logits is None else float(logits[i][j]))
                state = (combine, previous if combine else opener)
                rec = (total, path + (-j,))
                if state not in out or out[state] < rec:
                    out[state] = rec
        states = out
    return tuple(-j for j in max(states.values())[1])


def emit(slots, indices):
    text = INTRO[:-1]
    joined = False
    for slot, i in zip(slots, indices, strict=True):
        if not 0 <= i < len(slot.choices):
            raise ValueError("Unknown junction")
        choice = slot.choices[i]
        if joined and choice.startswith(","):
            raise ValueError("Three-clause run")
        text += choice + slot.body
        joined = choice.startswith(",")
    return text + "."


def recover(text, slots):
    """Independently parse surface slots, rejecting mutation, ambiguity or leftovers."""
    if not text.startswith(INTRO[:-1]):
        raise ValueError("Damaged introduction")
    restored = [INTRO]
    pos = len(INTRO) - 1
    joined = False
    for slot in slots:
        ok = [s for s in slot.choices if text.startswith(s + slot.body, pos)]
        if len(ok) != 1 or (joined and ok[0].startswith(",")):
            raise ValueError("Invalid clause or junction")
        joined = ok[0].startswith(",")
        pos += len(ok[0]) + len(slot.body)
        clause = (slot.original + slot.body).strip() + "."
        if clause != SOURCE[slot.identity]:
            raise ValueError("Inverse did not restore the statement")
        restored.append(clause)
    if text[pos:] != ".":
        raise ValueError("Unexpected suffix")
    return tuple(restored)
