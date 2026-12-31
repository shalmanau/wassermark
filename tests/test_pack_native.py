"""Portable, standard-library receiver and a strictly enumerated CPU bundle."""

import io
import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import pack_native
from wassermark.meaning_native import prepare, write
from wassermark.meaning_text import Edit


def test_reader_is_reproducible_and_runs_in_isolation(tmp_path):
    payload = "00ced13b"
    t = " ".join(f"Участники экспедиции номер {i} исследовали маршрут." for i in range(110))
    available = [Edit(*m.span(), "изучали") for m in re.finditer("исследовали", t)]
    packet = write(t, payload, prepare(t, available))
    assert packet
    file = tmp_path / "read.pyz"
    pack_native.write(file, pack_native.reader())
    assert file.read_bytes() == pack_native.reader()
    with ZipFile(file) as z:
        assert not any("editor" in n or "models/" in n for n in z.namelist())
    for source in (packet.text, " ".join(packet.text.lower().split())):
        p = subprocess.run(
            [sys.executable, "-IS", str(file)],
            input=source.encode(),
            capture_output=True,
            check=True,
            cwd=tmp_path,
        )
        assert p.stdout == payload.encode() + b"\n"
    p = subprocess.run(
        [sys.executable, "-IS", str(file)], input=b"", capture_output=True, cwd=tmp_path
    )
    assert p.returncode and not p.stdout


def test_only_expected_model_files_are_used(tmp_path, monkeypatch):
    weights = tmp_path / "files"
    weights.mkdir()
    (weights / "unrelated.dat").write_bytes(b"ignore me")
    file = weights / "test.json"
    file.write_bytes(b"{}")
    monkeypatch.setattr(
        pack_native, "RESOURCES", {"test.json": sha256(file.read_bytes()).hexdigest()}
    )
    bundle = pack_native.studio(weights)
    with ZipFile(io.BytesIO(bundle)) as z:
        assert z.testzip() is None
        files = {k.split("/", 1)[1]: z.read(k) for k in z.namelist()}
    sums = files.pop("SHA256SUMS").decode().splitlines()
    assert sums == [f"{sha256(b).hexdigest()}  {k}" for k, b in sorted(files.items())]
    assert set(k for k in files if k.startswith("models/")) == {"models/test.json"}
    assert files["read.pyz"] == pack_native.reader()
    assert b"torch" not in files["requirements.txt"]
    assert files["start.py"] and files["NOTICE.md"]
    file.write_bytes(b"0")
    with pytest.raises(ValueError, match="Unexpected bytes"):
        pack_native.studio(weights)


def test_native_bundle_digests_when_available():
    folder = os.getenv("WASSERMARK_RUNTIME")
    if not folder or not (Path(folder) / "substitute.json.gz").is_file():
        pytest.skip("S154-L resources not installed")
    assert set(dict(pack_native.resources(Path(folder)))) == {
        "models/" + k for k in pack_native.RESOURCES
    }


def test_wheels_pinned_and_extraneous_files_excluded(tmp_path, monkeypatch):
    import json

    name = "example-1-py3-none-any.whl"
    content = b"sample-package"
    digest = sha256(content).hexdigest()
    wheel = dict(name="example", version="1", filename=name, sha256=digest)
    monkeypatch.setattr(pack_native, "ROOT", tmp_path)
    (tmp_path / "wheels.json").write_text(json.dumps([wheel]))
    (tmp_path / "offline.py").write_text("# test only")
    (tmp_path / name).write_bytes(content)
    (tmp_path / "other.whl").write_bytes(b"not in manifest")
    files = dict(pack_native.offline(tmp_path))
    assert files["offline.lock"] == f"example==1 --hash=sha256:{digest}\n".encode()
    assert files["wheels/" + name] == content
    assert "wheels/other.whl" not in files
    (tmp_path / name).write_bytes(b"unexpected change")
    with pytest.raises(ValueError, match="digest"):
        dict(pack_native.offline(tmp_path))
    wheel["filename"] = "../extra.whl"
    (tmp_path / "wheels.json").write_text(json.dumps([wheel]))
    with pytest.raises(ValueError, match="Illegal wheel name"):
        dict(pack_native.offline(tmp_path))


def test_offline_installer_rejects_modified_file_before_setup(tmp_path):
    p = tmp_path / "offline.py"
    p.write_bytes((pack_native.ROOT / "offline.py").read_bytes())
    (tmp_path / "item").write_bytes(b"bad")
    (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  item\n")
    run = subprocess.run([sys.executable, "-IS", str(p)], capture_output=True, cwd=tmp_path)
    assert run.returncode != 0
    assert not list(tmp_path.glob(".local-*"))
    assert not run.stdout
