"""Portable, loopback-only editor with the optional fixed ruT5 graph."""

import argparse
import hashlib
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=3000)
    p.add_argument("--weights", type=Path, default=root.parent / "wassermark-weights")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not 1024 <= args.port <= 65535:
        p.error("Выберите порт от 1024 до 65535.")
    for row in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        file = (root / name).resolve()
        if root not in file.parents or not file.is_file():
            sys.exit("Не найден файл редактора. Распакуйте пакет ещё раз.")
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                sys.exit(
                    "Контрольная сумма редактора не совпала. Распакуйте пакет ещё раз."
                )
    weights = args.weights.resolve()
    model = weights / "rut5-ct2"
    if not (weights / "spiece.model").is_file() or not (model / "model.bin").is_file():
        sys.exit(
            "Распакуйте wassermark-weights рядом с папкой редактора или укажите --weights ПУТЬ."
        )
    sys.path[:0] = [str(root), str(root / "src")]
    for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        import uvicorn
        from research.landmark214.live import load
        from wassermark.meaning_app import app_for
        from wassermark.meaning_editor import Editor
        from wassermark.meaning_native import warmup

        load(model, weights)
        editor = Editor(root / "models", threads=1)
        warmup(editor.path)
        app = app_for(editor, orbit=(model, weights))
    except (ImportError, RuntimeError, ValueError) as err:
        sys.exit(f"Проверьте requirements-graph.txt и файлы ruT5. {err}")
    if args.check:
        print("Редактор, модель и проверка целостности готовы.")
        return
    print(
        f"Откройте http://127.0.0.1:{args.port}/ . Для остановки нажмите Ctrl+C.",
        flush=True,
    )
    uvicorn.run(
        app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning"
    )


if __name__ == "__main__":
    main()
