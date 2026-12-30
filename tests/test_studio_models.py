"""Use tiny stand-ins for every byte stream. No network or ML packages required."""
import hashlib
import io
import json
import shutil
import tarfile

import pytest

from scripts import studio_models as studio
from wassermark.meaning_syntax import _MODELS


def test_pinned_sources_match_research_and_editor():
    assert len(studio.FILES) == 14
    assert sum(size for _, size in studio.FILES.values()) == 440096750
    assert {name: pair[0] for name, pair in studio.SPECS["parser"]["files"].items()} == dict(_MODELS.values())
    run = json.loads((studio.RESEARCH / "meaning_ranking/run.json").read_bytes())
    assert studio.SPECS["rank"][0] == run["sha256"]
    assert studio.SPECS["tiny2"]["revision"] == run["model"]
    assert all(len(digest) == 64 and size > 0 for digest, size in studio.FILES.values())


@pytest.fixture
def local(tmp_path, monkeypatch):
    source = tmp_path / "source"
    data = {name: name.encode() for name in studio.FILES}
    for name in studio.SPECS["rut5"]["files"]:
        data["ru-t5/" + name] = data.get(name, ("ru-t5/" + name).encode())
    for name, payload in data.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        pair = [hashlib.sha256(payload).hexdigest(), len(payload)]
        if "/" in name:
            group, tail = name.split("/")
            spec = studio.SPECS["rut5" if group == "ru-t5" else group]
            monkeypatch.setitem(spec["files"], tail, pair)
        if name in studio.FILES:
            monkeypatch.setitem(studio.FILES, name, pair)
    monkeypatch.setattr(studio, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    return source, data


def test_offline_roundtrip_keeps_only_runtime_and_notice(tmp_path, local):
    source, data = local
    (source / "parser/log").write_bytes(b"ignore me")
    (source / "transfer.safetensors").write_bytes(b"unused")
    (source / "tiny2/adapter_config.json").write_bytes(b"unused")
    (source / "graph.json").rename(tmp_path / "original")
    (source / "graph.json").symlink_to(tmp_path / "original")
    target, copy = tmp_path / "runtime", tmp_path / "copy"
    target.mkdir()
    studio.main(["build", str(target), "--source", str(source)])
    studio.main(["check", str(target)])
    backup = tmp_path / "backup.tar.gz"
    studio.main(["pack", str(target), "--archive", str(backup)])
    assert backup.stat().st_mode & 0o077 == 0
    studio.main(["restore", str(copy), "--archive", str(backup)])
    for root in (target, copy):
        names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        assert names == set(studio.FILES) | {"NOTICE.md"}
        assert not any(p.is_symlink() for p in root.rglob("*"))
        for name in studio.FILES:
            assert (root / name).read_bytes() == data[name]
        assert (root / "NOTICE.md").read_bytes() == studio.NOTICE.read_bytes()
    studio.pack(copy, tmp_path / "second.tar.gz")
    assert backup.read_bytes() == (tmp_path / "second.tar.gz").read_bytes()
    with pytest.raises(FileExistsError):
        studio.pack(copy, backup)


@pytest.mark.parametrize("name", ["graph.json", "rank.safetensors", "parser/english-ewt.udpipe",
                                  "rut5-ct2/model.bin", "tiny2/config.json", "spiece.model"])
def test_wrong_hash_never_falls_back_to_download(tmp_path, local, name):
    source, data = local
    (source / name).write_bytes(b"x" * len(data[name]))
    with pytest.raises(ValueError, match="SHA-256"):
        studio.install(tmp_path / "out", studio.build, source, True)
    assert list(tmp_path.iterdir()) == [source]


def test_missing_author_and_nonempty_destination(tmp_path, local):
    source, _ = local
    (source / "rank.safetensors").unlink()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="rank.safetensors"):
        studio.install(out, studio.build, source, True)
    out.mkdir()
    (out / "keep").touch()
    with pytest.raises(ValueError, match="empty directory"):
        studio.install(out, studio.build, source)
    assert (out / "keep").exists()


@pytest.mark.parametrize("payload", [b"", b"bad", b"four"])
def test_rejects_truncated_corrupt_or_oversized_download(tmp_path, monkeypatch, payload):
    pair = [hashlib.sha256(b"abc").hexdigest(), 3]
    monkeypatch.setattr(studio, "urlopen", lambda url, timeout: io.BytesIO(payload))
    with pytest.raises(ValueError):
        studio.obtain(tmp_path / "missing", tmp_path / "model", pair, "https://example.invalid")


@pytest.mark.parametrize("extra", ["transfer.safetensors", "tiny2/adapter_config.json"])
def test_unpinned_model_cannot_silently_change_inference(local, extra):
    source, _ = local
    (source / extra).touch()
    with pytest.raises(ValueError, match="Unexpected"):
        studio.check(source)


@pytest.mark.parametrize("download", [False, True])
def test_raw_conversion_only_receives_verified_files(tmp_path, monkeypatch, local, download):
    source, data = local
    shutil.rmtree(source / "rut5-ct2")
    (source / "spiece.model").unlink()
    (source / "ru-t5/unrelated").touch()
    urls = {}
    if download:
        for group, name in (("tiny2", "model.safetensors"), ("rut5", "spiece.model"),
                            ("parser", "russian-syntagrus.udpipe")):
            url = studio.url_for(group, name)
            assert url.startswith("https://") and studio.SPECS[group]["revision"] in url
            path = source / ("ru-t5" if group == "rut5" else group) / name
            urls[url] = path.read_bytes()
            path.unlink()
        monkeypatch.setattr(studio, "urlopen", lambda url, timeout: io.BytesIO(urls.pop(url)))

    def convert(raw, dest):
        assert {p.name for p in raw.iterdir()} == set(studio.SPECS["rut5"]["files"])
        for p in raw.iterdir():
            assert p.read_bytes() == data["ru-t5/" + p.name]
        dest.mkdir()
        for name in studio.SPECS["rut5-ct2"]["files"]:
            (dest / name).write_bytes(data["rut5-ct2/" + name])

    monkeypatch.setattr(studio, "convert", convert)
    studio.install(tmp_path / "out", studio.build, source, download)
    assert not urls
    assert not (tmp_path / "out/ru-t5").exists()


@pytest.mark.parametrize("attack", ["escape", "link", "duplicate", "corrupt", "missing"])
def test_untrusted_archive_never_installs(tmp_path, local, attack):
    _, data = local
    backup = tmp_path / "bad.tar.gz"
    names = [*studio.FILES, "NOTICE.md"]
    data["NOTICE.md"] = studio.NOTICE.read_bytes()
    if attack == "duplicate":
        names.append(names[0])
    if attack == "missing":
        names.pop()
    with tarfile.open(backup, "w:gz") as tar:
        for name in names:
            info = tarfile.TarInfo(studio.PREFIX + name)
            payload = data[name]
            if name == "graph.json":
                if attack == "escape":
                    info.name = "../../outside"
                elif attack == "link":
                    info.type, info.linkname = tarfile.SYMTYPE, "../../outside"
                    payload = b""
                elif attack == "corrupt":
                    payload = b"!" * len(payload)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError):
        studio.install(tmp_path / "out", studio.restore, backup)
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "out").exists()
