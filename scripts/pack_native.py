"""Build the offline RU studio and its independent standard-library reader."""

from __future__ import annotations

import argparse
import io
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

try:
    from . import pack_studio as source
except ImportError:
    import pack_studio as source

RESOURCES = {
    "graph.json": "a4ffa361ded38379b55b2e8f108817fe3291169000f635bbadb1a8c401e95972",
    "parser/russian-syntagrus.udpipe": "16894d425ee328ace668a9d2f7ea5ff945468247d146333e8688f9200fa114e2",
    "substitute.json.gz": "49d001a9ceefb314f865762c6f310e5bf01b5b82b3c867fceef22ce18e8a76ec",
}
READ_MODULES = (
    "__init__",
    "word_payload",
    "meaning_protocol",
    "meaning_short_compat",
    "meaning_short_repair",
    "meaning_short",
    "meaning_text",
    "meaning_frame",
    "meaning_literal",
    "meaning_skeleton",
    "meaning_junction",
    "meaning_select",
    "meaning_sparse",
)
ROOT = source.ROOT / "research" / "meaning_runtime"
PREFIX = "wassermark-local/"


def zip_into(entries, prefix=""):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, content in sorted(entries.items()):
            item = ZipInfo(prefix + name, (2026, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(data) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(entries):
            raise ValueError("Invalid archive")
    return data.getvalue()


def reader():
    code = source.entries()
    names = [s + ".py" for s in READ_MODULES] + [s for s in source.ASSETS if s.endswith(".json")]
    entries = {"__main__.py": (ROOT / "reader.py").read_bytes()}
    for name in names:
        entries["wassermark/" + name] = code[source.PACKAGE + name]
    return zip_into(entries)


def resources(folder):
    for name, digest in RESOURCES.items():
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes in {name}")
        yield "models/" + name, data


def studio(folder):
    assets = {name: value for name, value in source.entries().items() if name.startswith("src/")}
    # No experimental weights, datasets, credentials or user documents.
    assets.update(resources(folder))
    assets["read.pyz"] = reader()
    for dest, name in {
        "start.py": "start.py",
        "NOTICE.md": "NATIVE-NOTICE.md",
        "requirements.txt": "requirements-native.txt",
        "README.md": "NATIVE.md",
    }.items():
        assets[dest] = (ROOT / name).read_bytes()
    assets["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {name}\n" for name, b in sorted(assets.items())
    ).encode()
    return zip_into(assets, PREFIX)


def write(out, blob):
    if out.is_symlink() or out.suffix not in (".pyz", ".zip"):
        raise ValueError("Expected an ordinary .zip or .pyz filename")
    with NamedTemporaryFile(dir=out.parent, delete=False) as f:
        f.write(blob)
    try:
        os.replace(f.name, out)
    finally:
        Path(f.name).unlink(missing_ok=True)
    print(sha256(blob).hexdigest(), len(blob), out.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path)
    args = p.parse_args()
    if args.out.suffix == ".pyz" and not args.models:
        write(args.out, reader())
    elif args.out.suffix == ".zip" and args.models:
        write(args.out, studio(args.models))
    else:
        p.error("Use .pyz for the reader, or .zip --models DIR for the studio")
