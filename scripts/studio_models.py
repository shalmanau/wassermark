"""Verify, assemble or privately back up the offline Wassermark Studio models."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

RESEARCH = Path(__file__).resolve().parents[1] / "research"
HERE = RESEARCH / "meaning_runtime"
SPECS = {
    **json.loads((RESEARCH / "meaning_capacity/models.json").read_bytes()),
    **json.loads((HERE / "models.json").read_bytes()),
}
NOTICE = HERE / "NOTICE.md"
FILES = {
    "graph.json": SPECS["graph"],
    "rank.safetensors": SPECS["rank"],
    **{f"{group}/{name}": pair for group in ("tiny2", "parser", "rut5-ct2")
       for name, pair in SPECS[group]["files"].items()},
    "spiece.model": SPECS["rut5"]["files"]["spiece.model"],
}
PREFIX = "wassermark-weights/"


def verify(path, expected):
    digest, size = expected
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    if path.stat().st_size != size:
        raise ValueError(f"Wrong size: {path} (expected {size} bytes)")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")


def check(folder):
    for name, expected in FILES.items():
        verify(folder / name, expected)
    # These directories are passed to model loaders. Extra adapters, weights
    # or configuration files can change what runs even with valid base files.
    for group in ("tiny2", "rut5-ct2"):
        for path in (folder / group).iterdir():
            if f"{group}/{path.name}" not in FILES:
                raise ValueError(f"Unexpected model file: {path}")
    if (folder / "transfer.safetensors").exists():
        raise ValueError("Unexpected transfer.safetensors")


def smoke(folder):
    from wassermark.meaning_editor import Editor

    editor = Editor(folder, threads=1)
    for sentence, expected in (
        ("В Москве открылась новая библиотека.", "Новая библиотека открылась в Москве."),
        ("They arrived on Tuesday.", "On Tuesday, they arrived."),
    ):
        records = editor.inspect(sentence, include_grammar=False)
        if not any(r.t == expected and all(map(math.isfinite, (r.fluency, r.direct, r.reverse)))
                   for r in records):
            raise ValueError(f"Studio inference failed on {sentence!r}")


def url_for(group, name):
    spec = SPECS[group]
    revision = spec["revision"]
    if group == "parser":
        return (f"https://raw.githubusercontent.com/jwijffels/udpipe.models.ud.2.5/{revision}/"
                f"inst/udpipe-ud-2.5-191206/{Path(name).stem}-ud-2.5-191206.udpipe")
    return f"https://huggingface.co/{spec['repo']}/resolve/{revision}/{name}"


def obtain(src, dst, expected, url=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_file():
        stream = src.open("rb")
    elif url and not src.exists() and not src.is_symlink():
        print(f"Downloading {dst.name}", flush=True)
        stream = urlopen(url, timeout=90)
    else:
        raise ValueError(f"Missing local file: {src}")
    # Hash the actual bytes copied, including local input to the converter.
    digest, size = expected
    h = hashlib.sha256()
    with stream, dst.open("xb") as output:
        while block := stream.read(1024 * 1024):
            if output.tell() + len(block) > size:
                raise ValueError(f"Oversized file: {src}")
            h.update(block)
            output.write(block)
        if output.tell() != size:
            raise ValueError(f"Wrong size: {src} (expected {size} bytes)")
    if h.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {src}")


def convert(raw, dest):
    # The converter sees only verified local files, never a remote model ID.
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from ctranslate2.converters import TransformersConverter

    TransformersConverter(str(raw)).convert(str(dest), quantization="int8")


def build(folder, source, download=False):
    # Both author artifacts must be present before any network access.
    for name in ("graph.json", "rank.safetensors"):
        obtain(source / name, folder / name, FILES[name])
    for group in ("tiny2", "parser"):
        for name, expected in SPECS[group]["files"].items():
            obtain(source / group / name, folder / group / name, expected,
                   url_for(group, name) if download else None)
    if (source / "rut5-ct2").is_dir():
        for name, expected in SPECS["rut5-ct2"]["files"].items():
            obtain(source / "rut5-ct2" / name, folder / "rut5-ct2" / name, expected)
        obtain(source / "spiece.model", folder / "spiece.model", FILES["spiece.model"],
               url_for("rut5", "spiece.model") if download else None)
    else:
        raw = folder.parent / "ru-t5"
        for name, expected in SPECS["rut5"]["files"].items():
            obtain(source / "ru-t5" / name, raw / name, expected,
                   url_for("rut5", name) if download else None)
        convert(raw, folder / "rut5-ct2")
        shutil.copyfile(raw / "spiece.model", folder / "spiece.model")


def pack(folder, archive):
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"Choose a new backup name: {archive}")
    check(folder)
    # Explicit names and synthetic headers avoid symlinks, source paths,
    # timestamps, user IDs and unrelated files in the local backup.
    with TemporaryDirectory(dir=archive.parent) as temp:
        out = Path(temp) / "backup"
        with out.open("xb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f,
                                                 compresslevel=5, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
                for name in sorted([*FILES, NOTICE.name]):
                    path = NOTICE if name == NOTICE.name else folder / name
                    info = tarfile.TarInfo(PREFIX + name)
                    info.mode = 0o600
                    info.size = path.stat().st_size
                    with path.open("rb") as stream:
                        tar.addfile(info, stream)
        out.chmod(0o600)
        os.link(out, archive)  # Atomic, never overwrite another backup.


def restore(folder, archive):
    # Only ordinary files of the pinned sizes can enter the new directory.
    sizes = {PREFIX + name: pair[1] for name, pair in FILES.items()}
    sizes[PREFIX + NOTICE.name] = NOTICE.stat().st_size
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or member.size != sizes.pop(member.name, None):
                raise ValueError(f"Unexpected archive member: {member.name!r}")
            path = folder / member.name.removeprefix(PREFIX)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as stream, path.open("xb") as output:
                shutil.copyfileobj(stream, output)
    if sizes:
        raise ValueError(f"Missing archive member: {next(iter(sizes))}")
    if (folder / NOTICE.name).read_bytes() != NOTICE.read_bytes():
        raise ValueError("Mismatched license notice")


def install(dest, prepare, *args):
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise ValueError(f"Choose a new or empty directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        folder = Path(temp) / "models"
        folder.mkdir(mode=0o700)
        prepare(folder, *args)
        check(folder)
        shutil.copyfile(NOTICE, folder / NOTICE.name)
        folder.replace(dest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("check", "Check the pinned sizes and SHA-256 digests"),
        ("build", "Assemble a new directory from local artifacts"),
        ("pack", "Save a private backup of a verified directory"),
        ("restore", "Restore a private backup to a new directory"),
    ):
        cmd = commands.add_parser(action, help=help_text)
        cmd.add_argument("folder", type=Path)
        if action == "check":
            cmd.add_argument("--smoke", action="store_true", help="Run the CPU editor on two sample sentences")
        elif action == "build":
            cmd.add_argument("--source", type=Path, required=True, help="Local model or author artifact directory")
            cmd.add_argument("--download", action="store_true", help="Fetch missing public weights (UDPipe CC BY-NC-SA 4.0)")
        else:
            cmd.add_argument("--archive", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        if args.action == "check":
            check(args.folder)
            if args.smoke:
                smoke(args.folder)
        elif args.action == "build":
            install(args.folder, build, args.source, args.download)
        elif args.action == "pack":
            pack(args.folder, args.archive)
        else:
            install(args.folder, restore, args.archive)
    except (OSError, EOFError, tarfile.TarError, ValueError, RuntimeError, ImportError) as exc:
        cli.error(str(exc))
    print(f"OK ({len(FILES)} model files, {sum(pair[1] for pair in FILES.values())} bytes)")


if __name__ == "__main__":
    main()
