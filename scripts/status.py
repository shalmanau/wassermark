"""Update the shared static status block. No credentials or runtime access."""
import argparse
from datetime import datetime
import html
from pathlib import Path
import re
from zoneinfo import ZoneInfo


def update(page, task, tests, alert="", title="Идёт исследование"):
    now = datetime.now(ZoneInfo("Europe/Minsk"))
    stamp = now.strftime("%d.%m.%Y · %H:%M Минск")
    text = page.read_text()
    text, count = re.subn(r"<small>НПК · Исследовательский журнал · [^<]+</small>",
                          f"<small>НПК · Исследовательский журнал · {stamp}</small>", text)
    if count != 1:
        raise ValueError("Missing or repeated date")
    warning = f'<p class="alert" role="alert">{html.escape(alert)}</p>\n' if alert else ""
    state = f'''<!-- blockers -->
{warning}<section class="state" aria-label="Статус">
<strong>{html.escape(title)}</strong>
<p>{html.escape(task)}</p>
<small>Автопроверки кода пройдены — {tests}. Страница обновляется автоматически.</small>
</section>'''
    text, count = re.subn(r"<!-- blockers -->.*?</section>", lambda _: state, text, flags=re.S)
    if count != 1:
        raise ValueError("Missing or repeated status")
    tmp = page.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task")
    p.add_argument("--tests", type=int, required=True)
    p.add_argument("--title", default="Идёт исследование")
    p.add_argument("--alert", default="")
    args = p.parse_args()
    for page in ("index.html", "results.html"):
        update(Path(__file__).resolve().parents[1] / "docs" / page, **vars(args))
