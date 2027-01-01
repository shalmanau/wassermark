"""The portable studio must stand alone, including its lazy writer imports."""
import ast
from hashlib import sha256
from importlib.util import find_spec
import subprocess
import sys
import tomllib
from zipfile import ZipFile

import pytest

from scripts import pack_studio as studio


def test_reproducible_zip_with_only_runtime_dependencies(tmp_path):
    dest = tmp_path / "studio.zip"
    first = studio.pack(dest)
    assert first == studio.pack(dest) == sha256(dest.read_bytes()).hexdigest()
    with ZipFile(dest) as zipfile:
        assert zipfile.testzip() is None
        assert len(zipfile.namelist()) == len(set(zipfile.namelist()))
        assert all(name.startswith("wassermark-studio/") for name in zipfile.namelist())
        files = {name.split("/", 1)[1]: zipfile.read(name) for name in zipfile.namelist()}
    sums = files.pop("SHA256SUMS").decode().splitlines()
    assert sums == [f"{sha256(data).hexdigest()}  {name}" for name, data in sorted(files.items())]
    assert b"--manual" in files["README.md"] and b"--models" in files["README.md"]
    assert b"wassermark-weights.tar.gz" in files["README.md"]

    meta = tomllib.loads(files["pyproject.toml"].decode())
    base = meta["project"]["dependencies"]
    assert set(base) == {"bchlib==2.1.3", "fastapi>=0.116,<1", "uvicorn>=0.34,<1"}
    assert set(meta["project"]["optional-dependencies"]) == {"models"}
    assets = {"studio/index.html", "studio/about.html", "studio/mark.svg",
              "studio/main.js", "studio/main.css", "meaning_anchors.json", "meaning_carriers.json", "meaning_junctions.json",
              "meaning_compact.json", "meaning_invariant.json", "meaning_contrast.json",
              "meaning_rank.json", "meaning_ladder.json"}
    assert set(meta["tool"]["setuptools"]["package-data"]["wassermark"]) == assets

    # Follow all relative imports, including imports inside method bodies.
    todo, seen = {"meaning_app", "__init__"}, set()
    while todo:
        module = todo.pop()
        seen.add(module)
        name = f"src/wassermark/{module}.py"
        tree = ast.parse(files[name])
        if module == "word_payload":
            assert [n.name for n in tree.body] == ["_indices", "BinaryBasis"]
        else:
            assert files[name] == (studio.ROOT / name).read_bytes()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                assert node.level == 1
                needed = {node.module} if node.module else {a.name for a in node.names}
                todo.update(needed - seen)
    assert set(files) == ({"pyproject.toml", "README.md"} |
                          {f"src/wassermark/{name}" for name in assets} |
                          {f"src/wassermark/{module}.py" for module in seen})
    for data in files.values():
        assert not any(token in data for token in
                       (b"/workspace/", b"-----BEGIN PRIVATE KEY", b"KAGGLE_API_TOKEN"))


def test_pack_rejects_linked_input_without_clobbering_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "ROOT", tmp_path.resolve())
    src = tmp_path / "src/wassermark"
    src.mkdir(parents=True)
    private = tmp_path / ".env"
    private.write_bytes(b"private")
    try:
        (src / "__init__.py").symlink_to(private)
    except OSError:
        pytest.skip("Symlinks not available on this filesystem")
    output = tmp_path / "studio.zip"
    output.write_bytes(b"old")
    with pytest.raises(ValueError, match="regular source file"):
        studio.pack(output)
    assert output.read_bytes() == b"old"


def test_installed_zip_manual_round_trip(tmp_path):
    for dependency in ("pip", "setuptools", "wheel", "uvicorn", "fastapi", "httpx"):
        if find_spec(dependency) is None:
            pytest.skip(f"Missing local dependency for offline installation: {dependency}")
    archive = tmp_path / "studio.zip"
    studio.pack(archive)
    with ZipFile(archive) as z:
        z.extractall(tmp_path)
    target = tmp_path / "installed"
    subprocess.run(
        [sys.executable, "-I", "-m", "pip", "install", "--no-index", "--no-cache-dir",
         "--disable-pip-version-check", "--no-deps", "--no-build-isolation", "--target",
         str(target), str(tmp_path / "wassermark-studio")],
        cwd=tmp_path, check=True, timeout=90,
    )
    # -I drops PYTHONPATH. Remove any editable checkout added by a .pth file.
    smoke = """
import json, runpy, sys
from pathlib import Path
target = Path(sys.argv[1])
sys.path[:] = [str(target)] + [p for p in sys.path
                             if not (Path(p).name == 'src' and (Path(p) / 'wassermark').is_dir())]
from fastapi.testclient import TestClient
import uvicorn, wassermark
assert Path(wassermark.__file__).resolve().is_relative_to(target)
started = []
uvicorn.run = lambda app, **kw: started.append(app)
sys.argv = ['meaning_app', '--manual']
runpy.run_module('wassermark.meaning_app', run_name='__main__')
source = ' '.join(f'M{i} gave Q{i} a tour.' for i in range(90))
edits = json.dumps([dict(old=f'gave Q{i}', new=f'offered Q{i}') for i in range(90)])
with TestClient(started[0], headers={'X-Wassermark':'1'}) as c:
    assert c.get('/').text.count('<textarea ') == 2
    for path in ('/about','/main.js','/main.css','/mark.svg'):
        assert c.get(path, follow_redirects=False).status_code == 200
    packet = c.post('/api/hide', json=dict(text=source, message='да', proposals=edits)).json()
    assert packet['ok'] and packet['text'] != source
    assert c.post('/api/reveal', json={'text':packet['text']}).json()['message'] == 'да'
assert 'torch' not in sys.modules and 'scipy' not in sys.modules
assert all(Path(module.__file__).resolve().is_relative_to(target)
           for key,module in sys.modules.items() if key.startswith('wassermark.'))
"""
    subprocess.run([sys.executable, "-I", "-c", smoke, str(target)],
                   cwd=tmp_path, check=True, timeout=90)
