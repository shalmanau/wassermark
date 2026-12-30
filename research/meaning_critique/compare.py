"""Сводка расхождений и сопоставление русских текстов по абзацам. Python 3.10+."""
import argparse
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from string import ascii_uppercase


def samples(root):
    sources = {r["id"]: r["text"] for r in json.loads(
        (root / "s115.json").read_text(encoding="utf-8"))}
    for path in sorted(root.glob("longdata/wiki-*-packet.json")):
        name = path.stem.removesuffix("-packet")
        packet = json.loads(path.read_text(encoding="utf-8"))
        keys = sorted(k for k in packet if len(k) == 16)
        if keys:
            if len(keys) > len(ascii_uppercase):
                raise ValueError(f"{name}: закончились буквенные обозначения")
            yield name, sources[name], {
                ascii_uppercase[i]: packet[key]["text"] for i, key in enumerate(keys)
            }
    for path in sorted(root.glob("bank3/wiki-*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        first = obj["outputs"][0]
        variants = {"0": first["text"] if first else None}
        if path.stem == "wiki-4462964":
            variants["web"] = (root / "browser-wiki-4462964.txt").read_text(encoding="utf-8")
        yield path.stem, obj["text"], variants


def chunks(text):
    return re.findall(r"(?:\w+|[^\w\s])\s*|\s+", text)


def alignment(src, dst):
    before, after = chunks(src), chunks(dst)
    assert "".join(before) == src and "".join(after) == dst
    changes = []
    for op, i, j, m, n in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if op != "equal":
            changes.append((i, j, "".join(after[m:n])))
    # Проверяем, что сводка охватила каждое отличие, включая пробелы.
    rebuilt = before[:]
    for i, j, new in reversed(changes):
        rebuilt[i:j] = [new]
    assert "".join(rebuilt) == dst
    return changes


def blocks(src, variants):
    parts = src.split("\n\n")
    others = {k: v.split("\n\n") for k, v in variants.items() if v is not None}
    if not all(len(texts) == len(parts) for texts in others.values()):
        raise ValueError("Разное число абзацев. Требуется отдельное выравнивание.")
    for number, p in enumerate(parts, 1):
        yield number, p, {k: alignment(p, v[number-1]) for k, v in others.items()}


def annotated(p, changes):
    """Все совпадающие фрагменты печатаются один раз, различия подписаны."""
    a = chunks(p)
    spans = sorted({(i, j) for ops in changes.values() for i, j, _ in ops})
    groups = []
    for i, j in spans:
        if groups and groups[-1][1] >= i:
            groups[-1][1] = max(groups[-1][1], j)
        else:
            groups.append([i, j])
    cursor = 0
    pieces = []
    for start, end in groups:
        pieces.append("".join(a[cursor:start]))
        origin = "".join(a[start:end])
        choices = {}
        for label, ops in changes.items():
            tokens = a[start:end]
            for i, j, new in reversed(ops):
                if start <= i and j <= end:
                    tokens[i-start:j-start] = [new]
            result = "".join(tokens)
            if result != origin:
                choices.setdefault(result, []).append(label)
        choices = ["".join(labels) + "→" + (result or "∅")
                   for result, labels in choices.items()]
        pieces.append("⟦" + (origin or "∅") + "¦" + "¦".join(choices) + "⟧")
        cursor = end
    return "".join(pieces + a[cursor:])


def date_stats(src, dst):
    """Сравниваем только полные обозначения года в источнике.

    Так «1339-го [полка]» и «к 2040-м годам» не попадут в счётчик дат.
    Знак ? означает, что однозначное выравнивание чисел не удалось.
    """
    skipped = ["?"] * 6
    years = short = mixed = switches = same_year = longest = 0
    for p, q in zip(src.split("\n\n"), dst.split("\n\n"), strict=True):
        pp = list(re.finditer(r"\d+", p))
        qq = list(re.finditer(r"\d+", q))
        if [m[0] for m in pp] != [m[0] for m in qq]:
            return skipped
        forms = []
        for a, b in zip(pp, qq, strict=True):
            full = re.match(r"[  ](год[ау])\b", p[a.end():])
            if len(a[0]) != 4 or not full:
                continue
            suffix = "-го" if full[1] == "года" else "-м"
            tail = q[b.end():]
            abbreviated = bool(re.match(suffix + r"\b", tail))
            if not abbreviated and not re.match(r"[  ]" + full[1] + r"\b", tail):
                return skipped
            forms.append((a[0], abbreviated))
        years += len(forms)
        short += sum(short_form for _, short_form in forms)
        mixed += len({short_form for _, short_form in forms}) > 1
        run = 1 if forms else 0
        longest = max(longest, run)
        for (prev, x), (year, y) in zip(forms, forms[1:]):
            switches += x != y
            same_year += x != y and prev == year
            run = run + 1 if x != y else 1
            longest = max(longest, run)
    return [years, short, mixed, switches, same_year, longest]


def pronouns(text):
    return len(re.findall(r"(?i)\bон\b", text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Каталог с s115.json, longdata и bank3")
    parser.add_argument("--inspect", nargs="+", help="Номера статей без wiki- для вывода сопоставления")
    parser.add_argument("--variant", help="Показать только один вариант в режиме --inspect")
    parser.add_argument("--changed", action="store_true", help="Только изменённые абзацы при просмотре")
    opts = parser.parse_args()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    fields = ["id", "variant", "source_chars", "result_chars", "changed_paragraphs",
              "all_paragraphs", "diff_blocks", "same_digit_sequences", "full_years_in_source",
              "years_shortened", "mixed_paragraphs", "form_switches", "same_year_switches",
              "longest_alternating_run", "on_source", "on_result"]
    if not opts.inspect:
        writer.writerow(fields)
    for name, src, versions in samples(opts.root):
        if opts.inspect:
            if name.removeprefix("wiki-") not in opts.inspect:
                continue
            if opts.variant:
                versions = {k:v for k,v in versions.items() if k == opts.variant}
                if not versions:
                    continue
            print(name, list(versions))
            for no, p, edits in blocks(src, versions):
                if opts.changed and not any(edits.values()):
                    continue
                print(no, annotated(p, edits))
        else:
            all_blocks = list(blocks(src, versions))
            for label, dst in versions.items():
                if dst is None:
                    writer.writerow([name, label, len(src), "null", "-", len(all_blocks)]
                                    + ["-"] * (len(fields) - 6))
                    continue
                nums = [len(edits[label]) for _, _, edits in all_blocks]
                same = re.findall(r"\d+", src) == re.findall(r"\d+", dst)
                writer.writerow([name, label, len(src), len(dst), sum(n > 0 for n in nums),
                                 len(nums), sum(nums), same, *date_stats(src, dst),
                                 pronouns(src), pronouns(dst)])


if __name__ == "__main__":
    main()
