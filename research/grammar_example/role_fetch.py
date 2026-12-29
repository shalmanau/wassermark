"""Fetch the two frozen public UDPipe data files to a user-supplied cache."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from .role_check import MODELS

BASE=("https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/"
      "17d6bbfb7f138f9ba2cf04692f15d892becf0246/inst/udpipe-ud-2.5-191206/")


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=True)
    for name,digest in MODELS.values():
        dest=folder/(name+".udpipe")
        if not dest.exists():
            with urlopen(BASE+name+"-ud-2.5-191206.udpipe",timeout=120) as conn:
                body=conn.read()
            if hashlib.sha256(body).hexdigest()!=digest:
                raise ValueError(f"Unexpected {name} download")
            dest.write_bytes(body)
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=digest:
                raise ValueError(f"Unexpected {name} cache")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    prepare(ap.parse_args().folder)
