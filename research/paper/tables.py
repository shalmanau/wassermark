"""Produce the paper tables directly from frozen blind decisions. No network access."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent
ARMS = {"kgw": "KGW", "clockmark": "ClockMark", "rim1": "Границы"}
CELLS = [("ru", "ar", "RU, AR 4B"), ("en", "ar", "EN, AR 7B"), ("en", "fast", "EN, Fast 7B")]


def data(name):
    return json.loads((RES / name).read_bytes())


def escape(s):
    translation = {"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$",
                   "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(translation.get(c, c) for c in s)


def entry(i, r):
    names = r["authors"]
    author = " и ".join(names) if len(names) <= 2 else names[0] + " и др."
    label = ("DOI " if r["id"].startswith("10.") else "arXiv ") + r["id"]
    url = "https://doi.org/" + r["id"] if r["id"].startswith("10.") else r["verified"]
    return (r"\par\hangindent=8mm\hangafter=1\noindent\makebox[8mm][l]{\wmstrong{[" +
            str(i) + r"]}}\textbf{" + escape(author) + "} (" + r["published"][:4] + "). " +
            escape(r["title"].rstrip(".")) + r". \href{" + url + "}{" + escape(label) + r"}.\par")


def references(dest):
    rows = data("paper/sources.json")
    assert len({r["id"] for r in rows}) == len(rows) == 20
    for part in (1, 2):
        start = 10*(part-1)
        out = [entry(i, r) for i, r in enumerate(rows[start:start+10], start+1)]
        (dest / f"references-{part}.tex").write_text("\n".join(out) + "\n")


def tex_table(headers, rows, tight=False):
    width = len(headers)
    preamble = r"{\tbl" + (r"\renewcommand{\arraystretch}{1.13}" if tight else "")
    table = [preamble, r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll" + "r"*(width-2) + "@{}}",
             r"\toprule", " & ".join(r"\textbf{" + text + "}" for text in headers) + r"\\", r"\midrule"]
    for row in rows:
        assert len(row) == width
        table.append(" & ".join(str(cell) for cell in row) + r"\\")
    return "\n".join(table + [r"\bottomrule", r"\end{tabular*}\par}", ""])


def controls(dest):
    controls = data("word_controls/results.json")
    rows = []
    assert len(controls["records"]) == 90
    assert [sum(r[m]["adjusted"] < .05 for r in controls["records"]) for m in ("raw", "all")] == [5, 0]
    for lang in ("ru", "en"):
        for method in ARMS:
            row = [lang.upper(), ARMS[method]]
            for a in (.01, .001):
                [s] = [r for r in controls["summary"] if (r["lang"], r["method"], r["level"]) == (lang, method, a)]
                for mode in ("raw", "all"):
                    lo, hi, _ = s[mode]
                    row.append(f"{lo}–{hi}")
            rows.append(row)
    title = ["Язык", "Чтение", r"1\pc", "С поправкой", r"0,1\pc", "С поправкой"]
    (dest / "controls.tex").write_text(tex_table(title, rows))


def matched(dest):
    pos = data("word_controls/positive.json")
    assert len(pos) == 36
    ru, en = data("word_boundary/results.json"), data("word_boundary_en/results.json")
    assert (len(ru["records"]), len(en["records"])) == (48, 96)
    tables = []
    speeds = []
    for lang, model, title in CELLS:
        s = ru["summary"] if lang == "ru" else en["summary"][model]
        for rule, name in ARMS.items():
            ref = s["0.01"][rule]
            column = [title if rule == "kgw" else "", name, ref["clean"], ref["all"], ref["quality_all"]]
            for a in (.01, .001):
                [c] = [v for v in pos if (v["lang"], v["model"], v["level"], v["method"], v["mode"]) ==
                       (lang, model, a, rule, "all")]
                assert c["all"] <= s[str(a)][rule]["all"] <= 12
                column.extend([c["all"], c["quality_all"]])
            tables.append(column)
        arms = [s[x] for x in ("plain", "kgw", "clockmark", "tracks")]
        secs = [row["sec_per100"] for row in arms]
        f = lambda n: f"{n:.2f}".replace(".", ",")
        overhead = (secs[-1]/secs[0]-1)*100
        speeds.append([title, " / ".join(str(r["quality"]) for r in arms), *map(f, secs),
                       ("+" if overhead > 0 else "") + f(overhead) + r"\pc"])
    title = ["Режим", "Метод", "Исх.", "Все", r"С $Q$", r"К1", r"С $Q$", r"К0,1", r"С $Q$"]
    (dest / "matched.tex").write_text(tex_table(title, tables, tight=True))
    (dest / "speed.tex").write_text(tex_table(
        ["Режим", r"$Q$ из 12", "Без", "KGW", "Clock", "Гран.", r"$\Delta$"], speeds, tight=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    references(args.dest)
    controls(args.dest)
    if not args.draft or (RES / "word_controls/positive.json").exists():
        matched(args.dest)
