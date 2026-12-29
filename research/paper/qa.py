"""Verify the assembled PDF, section order, vector figures and local reference targets."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote
import fitz

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "https://github.com/shalmanau/wassermark/blob/main/"


def verify(filename):
    from research.paper.replay import check

    document = fitz.open(filename)
    toc = document.get_toc()
    assert len(document) == len(toc) == 27
    assert [page for level, _, page in toc if level == 1] == list(range(1, 28))
    assert len(list(check())) == 8
    urls = set()
    for i, page in enumerate(document, 1):
        content = page.get_text()
        assert 595 < page.rect.width < 596 and 841 < page.rect.height < 843
        assert content.startswith("WASSERMARK") and content.strip().endswith("\n" + str(i)), i
        assert len(content) >= 800 and "\ufffd" not in content and "??" not in content, i
        assert " ".join(toc[i-1][1].split()) in " ".join(content.split()), (i, toc[i-1][1])
        for x0, y0, x1, y1, word, *_ in page.get_text("words"):
            assert 58 < x0 < x1 < 537 and 12 < y0 < y1 < 820, (i, word, x0, y0, x1, y1)
        if i in (6, 8, 18):
            assert len(page.get_drawings()) > 18, f"Missing vector figure on page {i}"
        for link in page.get_links():
            uri = link.get("uri")
            assert uri and uri.startswith("https://"), (i, link)
            urls.add(uri)
            if uri.startswith(PREFIX):
                relative = unquote(uri[len(PREFIX):].split("#")[0])
                assert (ROOT/relative).is_file(), (i, relative)
    sources = json.loads((ROOT/"research/paper/sources.json").read_bytes())
    for source in sources:
        expected = ("https://doi.org/" + source["id"]
                    if source["id"].startswith("10.") else source["verified"])
        assert expected in urls, expected
    assert "1277" in "".join(document[20].get_text().split())
    fonts = subprocess.check_output(["pdffonts", str(filename)], text=True).splitlines()[2:]
    assert fonts and all(re.match(r"^.*\s+yes\s+yes\s+yes\s+\d+\s+\d+\s*$", f) for f in fonts), fonts
    print(f"Verified {len(document)} pages, {len(toc)} bookmarks, {len(urls)} distinct destinations,"
          f" {len(sources)} references and {len(fonts)} embedded font subsets.")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    verify(Path(sys.argv[1]))
