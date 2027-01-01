"""Build a reproducible, source-only ZIP of the two-field Wassermark site."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "wassermark-studio/"
PACKAGE = "src/wassermark/"
MODULES = (
    "__init__", "meaning_app", "meaning_bag", "meaning_boundary", "meaning_command",
    "meaning_constructions", "meaning_editor", "meaning_frame", "meaning_mentions",
    "meaning_graph", "meaning_flex", "meaning_forms", "meaning_linearize",
    "meaning_values", "meaning_attribution", "meaning_dense",
    "meaning_native", "meaning_care", "meaning_pressure", "meaning_reviewcost", "meaning_skeleton", "meaning_junction", "meaning_reference", "meaning_substitute",
    "meaning_resilience", "meaning_witness",
    "meaning_rank", "meaning_channel", "meaning_burst", "meaning_ladder", "meaning_orbit", "meaning_unordered", "meaning_transport", "meaning_invariant", "meaning_contrast", "meaning_spread",
    "meaning_message", "meaning_compact",
    "meaning_alphabets", "meaning_literal", "meaning_models", "meaning_permute", "meaning_protocol", "meaning_provider",
    "meaning_select", "meaning_short", "meaning_short_compat", "meaning_short_repair",
    "meaning_sparse", "meaning_style", "meaning_subject", "meaning_syntax", "meaning_text",
)
ASSETS = ("meaning_anchors.json", "meaning_carriers.json", "meaning_junctions.json",
          "meaning_compact.json", "meaning_invariant.json", "meaning_contrast.json", "meaning_rank.json", "meaning_ladder.json", "studio/index.html", "studio/about.html",
          "studio/main.css", "studio/main.js", "studio/mark.svg")


def _read(name: str) -> bytes:
    path = ROOT / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected a regular source file: {name}")
    return path.read_bytes()


def _basis() -> bytes:
    # These are the only two names imported from the older word codec. Keep
    # their definitions verbatim, without bringing in its unrelated imports.
    source = _read(PACKAGE + "word_payload.py").decode()
    wanted = {"_indices": ast.FunctionDef, "BinaryBasis": ast.ClassDef}
    definitions = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted:
            if type(node) is not wanted.pop(node.name) or node.decorator_list:
                raise ValueError(f"Review the shared definition of {node.name}")
            definitions.append(ast.get_source_segment(source, node))
    if wanted:
        raise ValueError(f"Missing shared definitions: {sorted(wanted)}")
    return ("\n\n\n".join(definitions) + "\n").encode()


def _metadata() -> bytes:
    project = tomllib.loads(_read("pyproject.toml").decode())["project"]
    extras = project["optional-dependencies"]
    manual = extras["studio-lite"]
    models = [d for d in extras["studio"] if d not in manual]
    return f"""[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "wassermark-studio"
version = {json.dumps(project["version"])}
requires-python = {json.dumps(project["requires-python"])}
dependencies = {json.dumps(manual)}

[project.optional-dependencies]
models = {json.dumps(models)}

[project.scripts]
wassermark-studio = "wassermark.meaning_app:main"

[tool.setuptools]
package-dir = {{"" = "src"}}
packages = ["wassermark"]
include-package-data = false

[tool.setuptools.package-data]
wassermark = {json.dumps(ASSETS)}
""".encode()


def entries() -> dict[str, bytes]:
    names = [PACKAGE + module + ".py" for module in MODULES]
    names.extend(PACKAGE + asset for asset in ASSETS)
    files = {name: _read(name) for name in names}
    files[PACKAGE + "word_payload.py"] = _basis()
    files["pyproject.toml"] = _metadata()
    files["README.md"] = _read("research/meaning_runtime/PORTABLE.md")
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    return files


def pack(output: Path) -> str:
    if output.suffix != ".zip" or output.is_symlink():
        raise ValueError("Choose a regular .zip path")
    files = entries()
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / "studio.zip"
        with ZipFile(draft, "x") as archive:
            for name, data in sorted(files.items()):
                item = ZipInfo(PREFIX + name, (2026, 1, 1, 0, 0, 0))
                item.create_system = 3
                item.external_attr = 0o100644 << 16
                archive.writestr(item, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        with ZipFile(draft) as archive:
            if (archive.namelist() != [PREFIX + name for name in sorted(files)] or
                    any(archive.read(PREFIX + name) != data for name, data in files.items())):
                raise ValueError("ZIP verification failed")
        digest = sha256(draft.read_bytes()).hexdigest()
        os.replace(draft, output)
    return digest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="Destination .zip, replaced after verification")
    target = cli.parse_args().output
    print(f"{pack(target)}  {target}")
