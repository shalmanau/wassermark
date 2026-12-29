"""Fetch only the public pinned Wikinews collection, without credentials."""
from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

from .news import check, URL, SHA


def fetch(home):
    home = Path(home)
    home.mkdir(exist_ok=True,parents=True)
    dest = home/"wikinews.jsonl"
    if not dest.exists():
        temp = home/"wikinews.part"
        with urllib.request.urlopen(URL,timeout=100) as r, temp.open("wb") as w:
            while chunk:=r.read(512*1024):
                w.write(chunk)
                if w.tell()>46_000_000:
                    raise ValueError("unexpected file size")
        check(temp,SHA)
        temp.rename(dest)
    check(dest,SHA)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("home",type=Path)
    fetch(cli.parse_args().home)
