"""S27: an original microfiction brief, with equal facts and beats in both marked arms."""
from __future__ import annotations

from hashlib import sha256
import json
import re
from pathlib import Path

import numpy as np

from wassermark.event_code import EventKey
from wassermark.entities import normalize
from wassermark.event_extra import Q, aliases, terms
from wassermark.event_text import EventText, article

HERE = Path(__file__).parent
ARMS = ("plain", "direct", "note")
MODELS = ("ar", "fast")
SYSTEM = (
    "Write one finished paragraph of English fiction for young readers, about 80 to 105 words. "
    "Show how one person's action changes what another does. Vary the sentence openings. "
    "Weave each person's first name, home city and own object into the same sentence, once each, "
    "using the supplied spellings. Let the objects matter to what happens. "
    "Give only the story, with no title, list, introductions or comments on the task."
)
# Each beat is in the third person singular. The final payoff is left to the model.
TASKS = (
    ("At a virtual exhibition of cherished possessions, a visitor almost withdraws a photograph. "
     "Write the moment a stranger's memory changes the caption.",
     ("is embarrassed by how ordinary the picture looks",
      "recognizes a detail from childhood")),
    ("A podcast producer plans to cut a long pause from a programme about unexpected gifts. "
     "Show how the callers change that decision and let us hear the final sound.",
     ("falls silent while recalling a gift",
      "explains what the silence meant",
      "suggests how the broadcast should end")),
    ("An online class is making a digital time capsule. A vote on which possessions deserve a place "
     "ends in a tie. Show how a new rule changes what the class saves.",
     ("suggests choosing the most valuable entry",
      "objects to judging by price",
      "shares a personal memory",
      "proposes a different rule")),
    ("Two old friends find photographs with faded captions while sharing family memories online. "
     "Use one tiny visual clue to bring back a particular afternoon they spent together.",
     ("spots an odd detail in an old photograph",
      "remembers why it was there")),
    ("At a charity fair online, the final hour begins without a single bid. "
     "Tell how the donors rethink their descriptions and earn a response.",
     ("reads out the unsuccessful appeal",
      "tries telling a true story instead",
      "makes a change that draws the first bid")),
    ("A photographer must turn a set of portraits into one connected image for a community festival. "
     "Show a disagreement about the design and the unexpected solution the subjects find.",
     ("wants the objects in the foreground",
      "worries that the people will disappear",
      "notices something the portraits have in common",
      "suggests how to bring the pictures together")),
    ("During a remote writing workshop a shy participant cannot begin a story. "
     "Use a detail noticed by a partner to unlock the opening line. Include that line.",
     ("keeps deleting the first sentence",
      "offers a question about a familiar possession")),
    ("During a call between friends someone is about to discard a once treasured possession. "
     "Show how the others change that choice. End with a visible action.",
     ("wants to clear out old belongings",
      "recalls a regret about letting something go",
      "thinks of a way to keep the memory alive")),
    ("A theatre company is performing online with images of the actors' own belongings. "
     "A missed cue threatens the show. Let the audience mistake the recovery for part of the act.",
     ("misses the signal to begin",
      "improvises to fill the gap",
      "turns the mistake into a joke",
      "finds a way back to the original scene")),
    ("At the opening of a museum exhibition a visitor challenges its theme. "
     "Show how the contributors respond by inventing a better title. Tell us the new title.",
     ("starts defending the original title",
      "finds a connection the exhibition overlooked")),
    ("A storm has damaged the sound archive of a travelling exhibition. "
     "Tell how the contributors identify a lost recording using a clue from a possession.",
     ("recognizes a background noise",
      "connects it with a moment during the recording",
      "confirms the discovery with a second clue")),
    ("An illustrator invites readers from different cities to help finish a comic strip about "
     "everyday possessions. Make their ideas build on each other and end with the surprise in the final panel.",
     ("offers the beginning of a mystery",
      "adds a misleading clue",
      "spots a problem in the drawing",
      "turns it into a surprise ending")),
)


def specification(i):
    n = 2 + i%3
    assert len(TASKS[i][1]) == n
    bits = 16*(n-2)
    raw = np.random.default_rng([737832, i]).bytes(bits//8) if bits else None
    return n, raw, 737810+i


def reader(i):
    return EventText(EventKey.demo(specification(i)[2], q=Q), version="insert")


def events(i, arm):
    n, data, _ = specification(i)
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "plain":
        g = np.random.default_rng([737833, i])
        rows = tuple(zip(*(g.permutation(Q)[:n].tolist() for _ in range(3)), strict=True))
    else:
        rows = reader(i).encode(data, n=n)
    order = np.random.default_rng([737834, i]).permutation(n)
    return tuple(rows[j] for j in order)


def cast(i, arm):
    return terms(events(i, arm))


def note(j, who, where, thing, action):
    noun = article(thing)
    return (
        f"{who} from {where} owns {noun} and {action}.",
        f"{who}, who lives in {where} and owns {noun}, {action}.",
        f"The owner of {noun}, {who} from {where}, {action}.",
        f"A resident of {where}, {who} has {noun} and {action}.",
    )[j%4]


def input_facts(i, arm):
    _, beats = TASKS[i]
    roles = cast(i, arm)
    if arm == "note":
        return "Story background. " + " ".join(
            note(i+j, *triplet, beat) for j, (triplet,beat) in
            enumerate(zip(roles,beats,strict=True)))
    return "First name | Home city | Own possession | Action in the scene\n" + "\n".join(
        " | ".join((*triplet,beat)) for triplet,beat in zip(roles,beats,strict=True))


def task(i, arm):
    text = TASKS[i][0]+"\n\n"+input_facts(i, arm)
    # The GPU sampler is ordinary for every job. S26b is carried in the prompt.
    return dict(prompt=text, system=SYSTEM, source=i, arm=arm, channel="plain",
                prefix="", bits=0, payload=None, key=0, seed=737900+i)


def jobs():
    return [task(i,arm) for i in range(len(TASKS)) for arm in
            np.random.default_rng([737835,i]).permutation(ARMS).tolist()]


def check():
    if len(TASKS) != 12:
        raise ValueError("Wrong number of topics")
    for i, (prompt, beats) in enumerate(TASKS):
        for part in (SYSTEM, prompt, *beats, "First name Home city Own possession Action in the scene",
                     "Story background from owns and who lives in the owner of a resident has an"):
            if any(word in aliases() for word in re.findall(r"[^\W\d_]+", normalize(part))):
                raise ValueError(f"Unintended lexical cue in question {i}: {part}")
        assert events(i, "direct") == events(i, "note")
        ack = reader(i).read(events(i,"direct"))
        assert ack.detected and ack.size == specification(i)[0] and ack.data == specification(i)[1]
        for arm in ARMS:
            row = task(i, arm)
            assert all(row[field] == task(i, "plain")[field] for field in
                       ("system","source","seed","channel","bits","payload","key","prefix"))


def pack():
    check()
    data = jobs()
    raw = "".join(json.dumps(a,ensure_ascii=False)+"\n" for a in data).encode()
    out = HERE/"gpu_input.jsonl"
    if out.exists() and out.read_bytes() != raw:
        raise ValueError("The fixed input has changed")
    out.write_bytes(raw)
    print(len(data),sha256(raw).hexdigest())


if __name__ == "__main__":
    pack()
