"""Measure the exact marginal gain on frozen development edits after S120."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

from wassermark import meaning_editor, meaning_models, meaning_style
from wassermark.meaning_editor import Editor, allowed, local_edit
from wassermark.meaning_style import filtered
from wassermark.meaning_text import estimate
from .paired import labelled
from .pilot import inputs
from .report import valid
from .train import dump


def digest(module):
    return sha256(Path(module.__file__).read_bytes()).hexdigest()


def surface(text, edit):
    return text[:edit.start]+edit.text+text[edit.end:]


def offsets(text, units):
    result = []
    position = 0
    for unit in units:
        position = text.index(unit,position)
        result.append(position)
        position += len(unit)
    return result


def selection(folder, work):
    marks = {}
    for name in ("ufront", "sfront", "A-joined"):
        marks.update(json.loads((folder/(name+"_t5.json")).read_bytes()))
    grouped = defaultdict(list)
    for row in labelled(folder,work,"fit")[0]:
        if "ufit" not in row["votes"] or row["family"] not in ("news", "wiki"):
            continue
        reverse, direct = marks[row["id"]]
        if direct-reverse >= -2.5:
            grouped[row["doc"]].append(row)
    return grouped


def changes(text, units, rows):
    starts = offsets(text, units)
    updates = []
    for row in rows:
        number = row["sentence"]
        if row["from"] != units[number]:
            raise ValueError("Mismatched full input")
        edit = local_edit(row["from"],row["to"],starts[number],row["kind"],row["cost"])
        if edit is None:
            raise ValueError("Missing local edit")
        updates.append((row,edit))
    return updates


def comparison(editor, text, units, rows):
    updates = changes(text, units, rows)
    keep = set(filtered(text,[edit for _,edit in updates]))
    started = time.process_time()
    limit = time.monotonic()+3600
    base = list(editor.fast_edits(text,limit))
    proposals = editor.inspect(text,deadline=limit,include_grammar=False,practical=True)
    if time.monotonic() >= limit:
        raise TimeoutError("Incomplete control")
    base += [e for r in proposals if (e := allowed(r)) is not None]
    base = filtered(text,base)
    seen = {surface(text,e): e.kind for e in base}
    extra = []
    records = []
    for row, edit in updates:
        kind = seen.get(surface(text,edit))
        passed = edit in keep
        if kind is None and passed:
            extra.append(edit)
        records.append(dict(id=row["id"], approved=valid(row), kept=passed, match=kind))
    before = estimate(text,base)
    after = estimate(text,base+extra)
    return dict(records=records, previous=len(base), categories=dict(Counter(e.kind for e in base)),
                kept=len(keep), additional=len(extra), before=round(before,5), after=round(after,5),
                gain=round(after-before,5), seconds=round(time.process_time()-started,3))


def run(opt):
    editor = Editor(opt.runtime,seconds=3600,threads=1)
    modules = (meaning_editor, meaning_style, meaning_models)
    versions = {m.__name__:digest(m) for m in modules}
    groups = selection(opt.folder,opt.work)
    wikidocs = {d["id"]:d["text"] for d in json.loads(opt.prose.read_bytes())}
    docs = {}
    out = dict(versions=versions, scope="only_development_docs_with_additions", docs=docs)
    for name, family, units in inputs([opt.s84,opt.prose]):
        if not groups.get(name):
            continue
        text = wikidocs[name] if family=="wiki" else " ".join(units)
        docs[name] = comparison(editor,text,units,groups.pop(name))
        print(name,docs[name],flush=True)
        dump(opt.output,out)
    if groups:
        raise ValueError("Missing document")
    out["total"] = {key: round(sum(d[key] for d in docs.values()),5)
                    for key in ("kept","additional","gain")}
    print(out["total"])
    dump(opt.output,out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "work", "runtime", "s84", "prose", "output"):
        cli.add_argument(key,type=Path)
    run(cli.parse_args())
