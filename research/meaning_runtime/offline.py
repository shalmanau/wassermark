"""Install the checked local wheel set once, then run only on loopback."""

import hashlib
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path


def main():
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        sys.exit("Для автономного запуска нужен CPython 3.12. Другие варианты описаны в README.md.")
    supported = {
        ("Windows", "amd64"),
        ("Windows", "x86_64"),
        ("Linux", "x86_64"),
        ("Darwin", "arm64"),
    }
    if (platform.system(), platform.machine().lower()) not in supported:
        sys.exit("Для этой платформы используйте установку из requirements.txt согласно README.md.")
    base = Path(__file__).resolve().parent
    os.chdir(base)
    manifest = (base / "SHA256SUMS").read_text(encoding="utf-8")
    for line in manifest.splitlines():
        expected, name = line.split("  ", 1)
        path = (base / name).resolve()
        if (
            base not in path.parents
            or not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            sys.exit("Файлы отличаются от описи. Распакуйте архив заново.")
    tag = hashlib.sha256((base / "offline.lock").read_bytes()).hexdigest()[:12]
    folder = base / (".local-" + tag)
    python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = folder / ".installed"
    if not stamp.is_file() or not python.is_file():
        print("Подготовка локальных библиотек. Подключение к сети не требуется.", flush=True)
        if folder.is_symlink() or folder.resolve().parent != base:
            sys.exit("Не удалось создать локальную папку.")
        venv.EnvBuilder(with_pip=True, symlinks=False).create(folder)
        subprocess.run(
            [
                str(python),
                "-I",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "--no-cache-dir",
                "install",
                "--no-index",
                "--find-links",
                "wheels",
                "--require-hashes",
                "--only-binary=:all:",
                "--no-compile",
                "--quiet",
                "-r",
                "offline.lock",
            ],
            check=True,
        )
        stamp.write_text(tag)
    os.execv(str(python), [str(python), "-I", str(base / "start.py"), *sys.argv[1:]])


if __name__ == "__main__":
    main()
