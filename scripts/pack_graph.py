"""Distribute the ordinary offline editor together with an optional graph layer."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

try:
    from . import pack_native as native
except ImportError:
    import pack_native as native


RESEARCH = native.ROOT.parent
MODULES = {
    "holdout198": "attacks cache",
    "stress198": "generate protocol",
    "mixtures212": "algebra generate probe voices",
    "landmark214": "check graph live observation walks web",
    "outer217": "outer",
    "expand218": "generate",
    "density221": "code generate demo",
    "checked222": "transport",
}


def additional():
    items = {"research/__init__.py": b""}
    for topic, names in MODULES.items():
        items[f"research/{topic}/__init__.py"] = b""
        for name in names.split():
            path = RESEARCH / topic / (name + ".py")
            items[f"research/{topic}/{name}.py"] = path.read_bytes()
    items["research/stress198/models.json"] = (
        RESEARCH / "stress198/models.json"
    ).read_bytes()
    items["start-graph.py"] = (RESEARCH / "density221/start_graph.py").read_bytes()
    items["GRAPH.md"] = (RESEARCH / "density221/PORTABLE.md").read_bytes()
    items["requirements-graph.txt"] = (
        b"-r requirements.txt\nctranslate2==4.9.5\nsentencepiece==0.2.3\nnumpy==2.3.5\n"
    )
    items["examples/graph/source.txt"] = (
        RESEARCH / "meaning_original191/input.txt"
    ).read_bytes()
    for name in ("marked", "mixed", "all"):
        items[f"examples/graph/{name}.txt"] = (
            RESEARCH / f"landmark214/example/{name}.txt"
        ).read_bytes()
    return items


def pack(models, wheels):
    base = native.studio(models, wheels)
    with ZipFile(BytesIO(base)) as archive:
        data = {
            name.removeprefix(native.PREFIX): archive.read(name)
            for name in archive.namelist()
            if name != native.PREFIX + "SHA256SUMS"
        }
    extra = additional()
    if extra.keys() & data.keys():
        raise ValueError("Duplicated archive paths")
    data.update(extra)
    data["README.md"] = (
        "Дополнительный режим пересказа описан в GRAPH.md.\n\n".encode()
        + data["README.md"]
    )
    data["SHA256SUMS"] = "".join(
        f"{sha256(b).hexdigest()}  {name}\n" for name, b in sorted(data.items())
    ).encode()
    return native.zip_into(data, native.PREFIX)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--models", required=True, type=Path)
    p.add_argument("--wheels", type=Path)
    args = p.parse_args()
    native.write(args.out, pack(args.models, args.wheels))
