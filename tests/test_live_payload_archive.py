import os
from pathlib import Path

import pytest

from wassermark import live_payload_archive as source
from wassermark.live_mark import MarkError
from wassermark.live_payload_archive import PayloadArchive
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words


@pytest.fixture(scope="module")
def archive():
    path = os.environ.get("WM_TOKENIZER")
    if not path or not Path(path).is_file():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen3 tokenizer.json")
    return PayloadArchive(vocabulary(path))


def test_complete_catalogue_and_normalized_edits():
    archive = PayloadArchive(None)
    tasks = archive.examples()
    assert len({r["id"] for r in tasks}) == len(tasks) == 48
    assert {r["arm"] for r in tasks} == {"plain","local","local8","local16"}
    for spec in tasks:
        assert set(spec) == {"id","question","lang","model","arm","bits"}
        assert spec["lang"] == "ru" and spec["model"] == "ar4"
        row = archive.load(spec["id"])
        assert spec.items() <= row.items()
        assert set(row) == {*spec,"expected","text","edited"}
        x,y = words(row["text"]),words(row["edited"])
        assert sum(a != b for a,b in zip(x,y,strict=True)) == 1
        if row["bits"]:
            assert 0 <= row["expected"] < 2**row["bits"]
        else:
            assert row["expected"] is None
        row.clear()
        assert archive.load(spec["id"])["text"]


def test_no_arbitrary_ids_or_excessive_input():
    archive = PayloadArchive(None)
    for name in ([], None, "s38-00-local", "s38-13-local8", "../gpu_answers.json"):
        with pytest.raises(MarkError):
            archive.detect(name,"text")
        with pytest.raises(MarkError):
            archive.load(name)
    for text in (None, "z"*24001, "слово "*601):
        with pytest.raises(MarkError):
            archive.detect("s38-01-local8",text)


def test_reader_does_not_consult_expected_width_message_or_source(archive, monkeypatch):
    item = archive.load("s38-08-local16")

    def forbidden(*args, **kwargs):
        raise AssertionError("Reader cannot consult the answer or task file")

    monkeypatch.setattr(source, "_answers", forbidden)
    monkeypatch.setattr(source, "_catalogue", forbidden)
    # All four choices for this prompt use exactly the same published key.
    for arm in ("plain","local","local8","local16"):
        name = f"s38-08-{arm}"
        for version in ("text","edited"):
            result = archive.detect(name,item[version])
            assert result["profile"] == "heads" and result["channel"] == "experiment"
            assert result["detected"] and result["number"] == 38296 and result["bits"] == 16
        assert not archive.detect(name,"другой текст")["detected"]


def test_all_published_joint_decisions_at_one_percent(archive):
    counts = {arm:[0,0,0] for arm in ("plain","local","local8","local16")}
    for task in archive.examples():
        row = archive.load(task["id"])
        arm = row["arm"]
        hits = []
        for k in ("text","edited"):
            verdict = archive.detect(task["id"],row[k])
            assert verdict["detected"] == (verdict["p"] <= .01)
            if arm != "plain" and verdict["detected"]:
                assert (verdict["bits"],verdict["number"]) == (row["bits"],row["expected"])
            hits.append(verdict["detected"])
        for i,hit in enumerate([*hits, all(hits)]):
            counts[arm][i] += hit
        if task["id"] == "s38-12-local8":
            assert all(hits) and row["expected"] == 255
        if task["id"] == "s38-06-local16":
            for k in ("text","edited"):
                assert archive.detect(task["id"],row[k],.001)["number"] == 34709
    assert counts == {"plain":[0,1,0], "local":[9,9,9], "local8":[6,5,5], "local16":[2,2,2]}
