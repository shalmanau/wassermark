"""Signal-only readout before linguistic review. No post-selection of readers."""
import argparse
import json
from pathlib import Path
from statistics import median

from wassermark.lexical_pivot import Reader as Pivot, Lexicon
from wassermark.prose_generate import vocabulary
from .audit import (HERE, GROUPS, Reader as Split, load_common, secret, thresholds,
                    require, read, attempt, digest, save)
from .items import jobs
from .report import CELLS, paired_cluster


def summarize(path):
    lex = Lexicon(vocabulary(path))
    common = {language:load_common(language) for language in ("ru", "en")}
    rows = []
    for profile, families in GROUPS.items():
        folder = HERE / "evidence" / profile
        audit = read(HERE / f"audit_{profile}.json")
        for family in families:
            name = family + ".jsonl"
            lines = (folder / name).read_bytes()
            require(digest(lines) == audit[name], "unaudited results")
            queue = [j for j in jobs() if profile=="ar4" or j["lang"]=="en"]
            for data, item in zip(lines.splitlines(), queue, strict=True):
                row = json.loads(data)
                arm, lang, i = (row[k] for k in ("arm","lang","id"))
                require(all(row[k]==item[k] for k in ("id","lang","arm","seed","key")), "order")
                if arm not in ("plain","pivot","split"):
                    continue
                for rule in (("pivot","split") if arm=="plain" else (arm,)):
                    key = secret(row["key"])
                    reader = Pivot(lex,key,mode="H") if rule=="pivot" else Split(lex,key,common[lang])
                    obs = attempt(reader,row["text"],lang)
                    rows.append(dict(cell=family+"-"+lang, topic=i, arm=arm, reader=rule,
                                     cuts=thresholds(lang,row,rule), p=obs["values"],
                                     cpu_ms=obs["read_ms"]))
    summary = {}
    paired = {}
    for alpha in ("0.01","0.001"):
        for cell in (*CELLS,"total"):
            part = [r for r in rows if cell=="total" or r["cell"]==cell]
            out = {}
            for rule in ("pivot","split"):
                for arm in (rule,"plain"):
                    sub = [r for r in part if r["reader"]==rule and r["arm"]==arm]
                    require(len(sub)==(36 if cell=="total" else 9),"incomplete panel")
                    label = rule if rule==arm else "plain_"+rule
                    out[label]={k:sum(max(r["p"]["clean"],r["p"][k]) <= r["cuts"][alpha]
                                     for r in sub) for k in sub[0]["p"]}
            summary.setdefault(alpha,{})[cell]=out
        for outcome in ("clean","worst"):
            signed = [sum((1 if r["arm"]=="split" else -1) *
                          int(r["p"][outcome] <= r["cuts"][alpha]) for r in rows
                          if r["topic"]==i and r["arm"]!="plain") for i in range(1,10)]
            paired.setdefault(alpha,{})[outcome]=paired_cluster(signed)
    speed = {a:median(r["cpu_ms"] for r in rows if r["arm"]==a) for a in ("pivot","split")}
    return dict(counts=summary, contrasts=paired, median_cpu_ms=speed, rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tokenizer",type=Path)
    result=summarize(cli.parse_args().tokenizer)
    save(HERE/"signal.json",result)
    for k,v in result["counts"].items():
        print(k,v["total"])
    print(result["contrasts"],result["median_cpu_ms"])
