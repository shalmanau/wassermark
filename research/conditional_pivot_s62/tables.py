"""Produce tables matching the raw and matched-threshold sensitivity of S62."""
from pathlib import Path
import json


def percent(x):
    return f"{100*x:.2f}".replace(".",",")


def table(folder,methods):
    rows=["| Траектории | "+" | ".join(f"{m} при {a}" for a in ('1%','0,1%') for m in methods)+" |",
          "|---|"+"---:|"*(len(methods)*2)]
    for stage in ("cpu","fastcpu","ar4","paired"):
        report=json.loads((folder/(stage+".json")).read_text())
        for label,group in report["summary"].items():
            if stage in ("cpu","fastcpu"):
                label="CPU "+label
            def entry(m,a):
                stats=group[m][a]
                return " / ".join(percent(stats[s]["worst"]) for s in ("raw","adjusted"))
            rows.append("| "+label+" | "+" | ".join(entry(m,a) for a in ("0.01","0.001") for m in methods)+" |")
    return "\n".join(rows)


def projection(folder):
    rows=["| Контроль | Порог | H, п.п. | После, п.п. | Снижение | 95% по ключам |",
          "|---|---:|---:|---:|---:|---:|"]
    for lang in ('ru','en'):
        for name,proj in json.loads((folder/(lang+".json")).read_text())["projection"].items():
            for a in ("0.01","0.001"):
                p=proj[a]
                lo,hi=p["paired_interval"]
                rows.append(f"| {lang} {name} | {float(a)*100:g}% | {percent(p['sd_H'])} | "
                            f"{percent(p['sd_new'])} | {percent(p['reduction'])}% | "
                            f"[{percent(lo)}%, {percent(hi)}%] |".replace('0.1%', '0,1%'))
    return "\n".join(rows)


if __name__=="__main__":
    base=Path(__file__).parent
    print(projection(base))
    print()
    print(table(base,("H","mask","conditional")))
