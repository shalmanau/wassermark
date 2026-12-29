"""One fixed preprocessing step and local OCR for the two classroom pages."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from research.paper10 import ordered
from wassermark import live_paper as paper
from wassermark.exercise_reader import CompleteExerciseReader, ExerciseKey
from wassermark.live_mark import MarkError

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "output/pdf/s30-lesson.pdf"


def _assert_public(index, raw):
    text = paper.prepare(raw)
    assert text == ordered.prepare(" ".join(raw.split()), mode="order").text
    # Neither public exercise needs a prose model or tokenizer.
    reader = CompleteExerciseReader(None, ExerciseKey.demo(2039))
    hit = reader.detect(text, alpha=.001)
    assert hit.detected and hit.p <= .001
    expected = (2026).to_bytes(2, "big") if index == 1 else "парк".encode()
    assert hit.bits == 8 * len(expected)
    assert hit.value.to_bytes(hit.bits // 8, "big") == expected


@pytest.mark.parametrize("index", [1, 2])
def test_printout_includes_whole_page_and_public_payload(index):
    doc = json.loads((ROOT / "research/paper10/transcripts.json").read_bytes())["documents"]["demo"]
    assert hashlib.sha256(PDF.read_bytes()).hexdigest() == doc["pdf"]
    source = paper.page(index)
    assert source.split() == doc["trials"][f"{index}_full_300"]["source"].split()
    if shutil.which("pdftotext"):
        extract = subprocess.check_output(["pdftotext", "-layout", "-f", str(index),
                                           "-l", str(index), str(PDF), "-"], timeout=10)
        assert extract.decode().split() == source.split()
    _assert_public(index, source)


def test_wrong_indices_empty_input_and_bilingual_conflict_are_refused():
    for index in (0, 3, 1.0, True, "2", None):
        with pytest.raises(MarkError):
            paper.page(index)
    for text in ("", " \n ", None, "a" * (paper.MAX_TEXT+1),
                 paper.page(1).replace("lightweight", "heavy"),
                 paper.page(2).replace("orders a wig", "orders a hat")):
        with pytest.raises(MarkError):
            paper.prepare(text)


def _image(fmt="PNG", size=(10, 6)):
    image = pytest.importorskip("PIL.Image")
    out = BytesIO()
    opts = {}
    if fmt == "PNG":
        png = pytest.importorskip("PIL.PngImagePlugin")
        info = png.PngInfo()
        info.add_text("Comment", "metadata must not be sent")
        opts["pnginfo"] = info
        frame = image.new("RGBA", size, (0, 0, 0, 0))
    else:
        frame = image.new("RGB", size, "white")
    frame.save(out, format=fmt, **opts)
    return out.getvalue()


def test_not_an_image_oversized_animated_or_unknown_language(monkeypatch):
    def never(*args, **kwargs):
        pytest.fail("Invalid input was sent to OCR")
    monkeypatch.setattr(paper.subprocess, "run", never)
    image = pytest.importorskip("PIL.Image")
    animation = BytesIO()
    image.new("RGB", (10, 8), "white").save(
        animation, format="PNG", save_all=True, append_images=[image.new("RGB", (10, 8))])
    for raw, language in [(b"", "en"), (None, "en"), (b"%PDF-1.6", "auto"),
                          (b"x" * (paper.MAX_BYTES + 1), "en"), (_image(), "--help"),
                          (_image("GIF"), "ru"), (_image(size=(10001, 1)), "auto"),
                          (animation.getvalue(), "ru")]:
        with pytest.raises(MarkError):
            paper.ocr(raw, language)
    monkeypatch.setattr(paper, "MAX_PIXELS", 59)
    with pytest.raises(MarkError):
        paper.ocr(_image(), "en")


def test_only_pinned_local_models(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_TESSDATA", str(tmp_path))
    monkeypatch.setattr(paper.shutil, "which", lambda _: "/usr/bin/tesseract")
    for lang in ("rus", "eng"):
        (tmp_path / f"{lang}.traineddata").write_bytes(b"wrong model")
    assert not paper.ocr_available()
    with pytest.raises(MarkError, match="WM_TESSDATA"):
        paper.ocr(_image())


@pytest.mark.parametrize("fmt,language,actual", [
    ("PNG", "auto", "rus+eng"), ("JPEG", "ru", "rus"), ("PNG", "en", "eng"),
])
def test_ocr_passes_only_visible_pixels_by_pipe(monkeypatch, fmt, language, actual):
    monkeypatch.setattr(paper, "_tools", lambda: ("tesseract", Path("/test-models")))

    def invoke(cmd, **kwargs):
        assert cmd[:3] == ["tesseract", "stdin", "stdout"]
        assert cmd[cmd.index("-l")+1] == actual
        assert kwargs["timeout"] == 15 and kwargs["check"] is True
        assert kwargs["env"]["OMP_THREAD_LIMIT"] == "1"
        assert kwargs["input"] == b"P5\n10 6\n255\n" + bytes([255]) * 60
        return SimpleNamespace(stdout="Первая строка\nSecond line\n".encode())

    monkeypatch.setattr(paper.subprocess, "run", invoke)
    assert paper.ocr(_image(fmt), language) == "Первая строка\nSecond line"


def test_ocr_errors_and_lock_release(monkeypatch):
    monkeypatch.setattr(paper, "_tools", lambda: ("tesseract", Path("/models")))

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("tesseract", 15)
    monkeypatch.setattr(paper.subprocess, "run", timeout)
    with pytest.raises(MarkError, match="15 секунд"):
        paper.ocr(_image())
    for output in (b"\n", b"a" * (paper.MAX_TEXT + 1), b"\xff"):
        monkeypatch.setattr(paper.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output))
        with pytest.raises(MarkError) as err:
            paper.ocr(_image())
        assert "ещё распознаётся" not in str(err.value)


@pytest.mark.parametrize("index,fmt", [(1, "png"), (2, "jpeg")])
def test_local_ocr_with_installed_study_files(index, fmt):
    if not paper.ocr_available() or not shutil.which("pdftoppm"):
        pytest.skip("Optional pinned Tesseract models, Pillow and Poppler required")
    data = subprocess.check_output(["pdftoppm", "-r", "150", "-f", str(index), "-l", str(index),
                                    "-singlefile", "-" + fmt, str(PDF)], timeout=15)
    _assert_public(index, paper.ocr(data, "auto"))
