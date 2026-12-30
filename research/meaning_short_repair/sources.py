"""Use frozen local corpora and editor outputs, without copying prose into Git."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from research.meaning_joint import editor
from research.meaning_joint.prepare import tidy
from research.meaning_lab.ceiling import values
from research.meaning_mentions.bench import load as biographies
from wassermark import meaning_text as core
from wassermark.meaning_editor import local_edit
from wassermark.meaning_mentions import mention_edits

HOME = Path(__file__).parent
KEYS = (core.SEED, core.SEED+b"/test-1", core.SEED+b"/test-2")
FAST = tuple("wiki-" + x for x in
             "4293724 4293767 4338346 4339325 4378527 4378876 4414379 4415640".split())
DEV = tuple("wiki-" + x for x in "4462917 4462964 4463057 4463076 4463078 4463106".split())
VOCAB = frozenset(json.loads((HOME/"fit.json").read_text())["all"]["vocabulary"])
CORPUS = "d53e92f41a26ff8cd63d73cbdd3d7e1db2541a4104bdd99397a57e4d76b055c5"
S89 = "0a68b1643fdca1db377a5b0583761f294df63d554c8854560dab4a5a07c47c6b"


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"different inputs in {path}")
    return json.loads(raw)


@dataclass(frozen=True)
class Document:
    family: str
    label: str
    text: str
    edits: tuple[core.Edit, ...]

    def information(self):
        p = core._pieces(self.text)
        options = [asdict(e) for e in self.edits]
        digest = sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
        return dict(family=self.family, doc=self.label, words=len(p.tokens), n=p.n,
                    count=len(self.edits), text_sha256=sha256(self.text.encode()).hexdigest(),
                    edits_sha256=digest, compact_bits=round(core.estimate(self.text, self.edits), 5))


def bank(root, name, ids):
    for label in ids:
        path = root/name/(label+".json")
        if not path.is_file():
            raise FileNotFoundError(path)
        row = json.loads(path.read_bytes())
        yield Document(name, label, row["text"], tuple(core.Edit(**x) for x in row["edits"]))


def subject(root):
    folder = root/"channel"/"subject"/"primary_p5"/"edits"
    manifest = json.loads((HOME.parent/"meaning_subject"/"primary.json").read_text())
    for item in manifest["rows"]:
        label = item["id"]
        row = json.loads((folder/(label+".json")).read_text())
        text = row["text"]
        edits = tuple(core.Edit(**x) for x in row["combined"])
        assert sha256(text.encode()).hexdigest() == item["text_sha256"]
        base = Document("bank2", label, text, edits[:item["bank_count"]])
        assert base.information()["edits_sha256"] == item["edits_sha256"]
        yield base
        yield Document("s108", label, text, edits)


def s84(root, names):
    docs = checked(root.parent/"s84"/"corpus.json", CORPUS)
    s89 = editor.unpack(docs, checked(editor.EDITS, S89))
    additions = defaultdict(list)
    if set(names) & {"s90", "s96s99", "joint"}:
        for folder, pairs in (("meaning_permute", "dev2pairs.json"),
                              ("meaning_constructions", "c96/dev_pairs.json")):
            manifest = json.loads((HOME.parent/folder/"dev.json").read_text())
            rows = checked(root/"syntax"/pairs, manifest["pairs_sha256"])
            for row in rows:
                additions[row["doc"], row["sentence"]].append(row)
    for doc in docs:
        label = doc["id"]
        sentences = list(map(tidy, doc["sentences"]))
        text = " ".join(sentences)
        edits, permuted, more = [], [], []
        offset = 0
        for i, original in enumerate(sentences):
            if label in s89 and i < len(s89[label]):
                for proposal in s89[label][i]:
                    if e := values(text, original, proposal, offset, "S89-E"):
                        edits.append(e)
            for row in additions[label, i]:
                src = row.get("from", row.get("original"))
                assert tidy(src) == original
                alt = row.get("to", row.get("edited"))
                e = local_edit(original, tidy(alt), offset, row["kind"], row["cost"])
                if e:
                    (permuted if "from" in row else more).append(e)
            offset += len(original)+1
        if label in s89 and "s89" in names:
            yield Document("s89", label, text, tuple(edits))
        if "s90" in names:
            yield Document("s90", label, text, tuple(permuted))
        if "s96s99" in names or "joint" in names:
            all_edits = tuple(permuted + more) + mention_edits(text)
            if "s96s99" in names:
                yield Document("s96s99", label, text, all_edits)
            if "joint" in names and label in s89:
                yield Document("joint", label, text, tuple(edits) + all_edits)


def sources(root, names):
    if "fast" in names:
        yield from bank(root, "fast", FAST)
    if "bank3" in names:
        yield from bank(root, "bank3", FAST+DEV)
    if "bank3_long" in names:
        yield from bank(root, "bank3", FAST)
    if "bank3_dev" in names:
        yield from bank(root, "bank3", DEV)
    if {"s89", "s90", "s96s99", "joint"} & set(names):
        yield from s84(root, names)
    if {"s108", "bank2"} & set(names):
        for doc in subject(root):
            if doc.family in names:
                yield doc
    if "s99" in names:
        for part in ("dev", "test"):
            for row in biographies(root/"channel"/"mentions"/"bios.json", part):
                yield Document("s99", f"{row['lang']}-{row['index']}", row["text"],
                               tuple(mention_edits(row["text"])))
