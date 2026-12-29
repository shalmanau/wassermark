"""Model-free checks for the studio wiring, plus optional archived Qwen replays."""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wassermark import word_heads, word_tracks
from wassermark.live_experimental import Experimental
from wassermark.live_mark import MarkError
from wassermark.projected_race import generate_ar
from wassermark.prose_generate import vocabulary
from wassermark.walsh_clock import Decoding

KEY = bytes(range(32))


class Tiny:
    """One ID per letter, with a separate alphabet for ordinary word starts."""

    @staticmethod
    def to_str():
        return "toy-alphabet"

    @staticmethod
    def id_to_token(i):
        return "Ġ" + chr(i - 4096) if i >= 4096 else chr(i)

    def decode(self, ids, **kwargs):
        return "".join(self.id_to_token(i).replace("Ġ", " ") for i in ids)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        ids = [ord(c) + (4096 if i and text[i-1] == " " else 0)
               for i, c in enumerate(text) if c != " "]
        return SimpleNamespace(ids=ids, tokens=[self.id_to_token(i) for i in ids])


@pytest.fixture
def studio(monkeypatch):
    # Test the sampling and routing contract offline, never relax the pin in production.
    digest = hashlib.sha256(Tiny.to_str().encode()).hexdigest()
    for module in (word_heads, word_tracks):
        monkeypatch.setattr(module, "QWEN_SERIALIZED", digest)
    return Experimental(Tiny(), KEY)


def test_wrong_tokenizer_and_key_fail_closed():
    with pytest.raises(ValueError, match="boundary"):
        Experimental(Tiny(), KEY)
    with pytest.raises(ValueError, match="32 bytes"):
        Experimental(Tiny(), b"bad")


def test_writer_validates_width_value_and_profile(studio):
    for args in [("rim", 8, 0), ("rim", 0, 0), ("local", 0, False),
                 ("heads", 16, -1), ("heads", 16, 65536), ("local", 8, 256),
                 ("heads", 8, None), ("heads", 8, True), ("local", False, None),
                 ("local", 1, 0), ("local", 8.0, 1), ("auto", 0, None)]:
        with pytest.raises(MarkError):
            studio.writer(*args)
    for profile, text, level in [("auto", "", .01), ("rim", 0, .01),
                                 ("heads", "a" * 24_001, .01), ("local", "", "1%"),
                                 ("local", "", 0), ("rim", "", float("nan")), ("rim", "", 1)]:
        with pytest.raises(MarkError):
            studio.detect(profile, text, level)


@pytest.mark.parametrize("profile", ["rim", "local", "heads"])
def test_short_and_retyped(studio, profile):
    result = studio.detect(profile, "Ёж, и ёж! 37")
    assert result == studio.detect(profile, "еж и еж")
    assert result["count"] == 3 and result["reason"] == "short"
    assert result["p"] == 1 and not result["detected"]
    assert result["number"] is None and "guess" not in result
    assert result["channel"] == "experiment" and result["profile"] == profile
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("profile", ["local", "heads"])
def test_no_guess_on_refusal_or_tie(studio, profile, monkeypatch):
    c = {0: Decoding(0, .7, 1, 40, 40), 8: Decoding(29, .002, 1, 40, 40),
         16: Decoding(771, .1, 1, 40, 40)}
    monkeypatch.setattr(getattr(studio, profile), "candidates", lambda text: c)
    text = "one two three four five six seven eight"
    assert studio.detect(profile, text)["number"] == 29
    for level, reason in [(.001, "outside"), (.01, "tie")]:
        if reason == "tie":
            c[16] = Decoding(771, .002, 1, 40, 40)
        out = studio.detect(profile, text, alpha=level)
        assert not out["detected"] and out["reason"] == reason
        assert out["bits"] == 0 and out["number"] is None and "guess" not in out
        assert out["nominal"] == level and out["p"] == .006
        assert "certificate" not in out


def _mock_model(tok):
    # Fixed positive mass on 26 one-token words. Exercise the actual AR loop.
    logits = np.full(4300, -np.inf, dtype=np.float32)
    logits[4096+97:4096+123] = 0
    llm = SimpleNamespace(
        tokenize=lambda *a, **kw: [0], detokenize=lambda ids: tok.decode(ids).encode(),
        n_ctx=lambda: 2048, n_vocab=lambda: len(logits), token_eos=lambda: -1,
        reset=lambda: None, eval=lambda ids: None, _ctx=SimpleNamespace(get_logits=lambda: logits))
    return SimpleNamespace(llm=llm, model="ar4")


@pytest.mark.parametrize("profile,bits,value", [
    ("rim", 0, None), ("local", 0, None), ("heads", 0, None),
    ("local", 8, 0), ("local", 16, 65535), ("heads", 8, 255), ("heads", 16, 0),
])
def test_ar_end_to_end_and_certificate_scope(studio, profile, bits, value):
    writer = studio.writer(profile, bits, value)
    text, meta = generate_ar(_mock_model(writer.tok), writer,
                             [{"role": "user", "content": "Explain."}], mode="marked",
                             bit=None, seed=13, incremental=True, length="detailed",
                             temperature=.75, limit=48)
    assert meta["matching"] == meta["races"] == 48
    result = studio.detect(profile, text, alpha=.001)
    assert result["detected"] and (result["bits"], result["number"]) == (bits, value)
    assert studio.detect(profile, text.upper().replace(" ", " – "), .001) == result
    if bits or profile == "heads":
        assert "certificate" not in result
    else:
        cert = result["certificate"]
        assert cert["certified"] and cert["worst"] <= .001
        assert cert["worst"] == max(cert[k] for k in ("clean", "substitution", "insertion", "deletion"))
        assert result["certificate_scope"] == "presence_only"
        if profile == "rim":
            assert result["certificate_profile"] == "rim1" and cert["clean"] == result["p"]
        else:
            assert result["certificate_profile"] == "S32"
            assert cert["clean"] == word_heads.HeadReader(writer).detect(text)
            assert result["p"] != cert["clean"]


def test_fast_prefix_protocol(studio):
    torch = pytest.importorskip("torch")
    from wassermark.projected_fast import PrefixChoice
    from wassermark.qwen25 import MASK
    logits = torch.full((1, MASK + 1), -torch.inf)
    logits[:, 4096+97:4096+123] = 0
    for profile, bits, value in [("rim", 0, None), ("local", 8, 3), ("heads", 16, 715)]:
        writer = studio.writer(profile, bits, value)
        choice = PrefixChoice(writer, number=None, seed=13)
        output = torch.tensor([97, 4096+97, MASK])
        choice.choose(logits, [2], output)
        assert choice.used == {writer.address(output[:2].tolist())}
        assert output[2] != MASK


def test_archived_qwen_readers():
    path = os.environ.get("WM_TOKENIZER")
    if not path or not Path(path).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen3 vocabulary")
    from research.payload_boundary.boundary import BoundaryPayload
    tok = vocabulary(path)
    research = Path(__file__).resolve().parents[1] / "research"
    for filename, profile in [("word_boundary/answers.json", "rim"),
                              ("payload_boundary/gpu_answers.json", "heads")]:
        data = json.loads((research / filename).read_bytes())
        rows = data if isinstance(data, list) else data["answers"]
        key = np.random.default_rng([8, rows[0]["key"]]).bytes(32)
        live = Experimental(tok, key)
        reference = BoundaryPayload(tok, key, score_law=live.local.score_law)
        for row in rows:
            if row["key"] != rows[0]["key"]:
                continue
            text = row["text"]
            if profile == "rim":
                cert = live.detect(profile, text)["certificate"]
                assert cert["clean"] == live.rim.detect(text)
                assert cert["worst"] == live.rim.certify(text).worst
            else:
                assert live.heads.candidates(text) == reference.candidates(text)
                assert live.local.candidates(text)[0] == live.heads.candidates(text)[0]
