import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from wassermark import text_cli as cli
from wassermark.combined import CombinedKey
from wassermark.joint_reader import JointKey
from wassermark.event_reader import UniversalKey
from wassermark.daylight_reader import DaylightKey
from wassermark.exercise_reader import ExerciseKey
from wassermark.paired_examples import DOMAINS,key,read,select

class Toy:
    def encode(self,text,*,add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_languages_and_payloads():
    for idx,domain in enumerate(DOMAINS):
        for bits,value in [(0,None),(8,0),(8,255),(16,0),(16,65535)]:
            k=key(2039)
            steps=select(idx,k,bits,value)
            for lang in ('ru','en'):
                got=read(cli.example(domain,lang,steps),k,alpha=.001)
                assert got.detected and (got.bits,got.value)==(bits,value)


def test_keys_private_and_never_overwrite(tmp_path,capsys):
    path=tmp_path/"test.wmkey"
    cli.main(["keygen",str(path)])
    first=path.read_bytes()
    assert first==ExerciseKey.from_bytes(first).to_bytes()
    assert path.stat().st_mode & 0o077==0
    with pytest.raises(SystemExit):
        cli.main(["keygen",str(path)])
    assert path.read_bytes()==first
    path.chmod(0o644)
    with pytest.raises(PermissionError):
        cli.key_material(SimpleNamespace(key_file=path))
    assert capsys.readouterr().out==""


def test_retyped_and_edited_text(tmp_path,capsys,monkeypatch):
    monkeypatch.setenv("WM_TOKENIZER","dummy")
    monkeypatch.setattr(cli,"vocabulary",lambda _: Toy())
    public=["--demo-key","2039"]
    cli.main(["example","train",*public,"--value","2026"])
    msg=capsys.readouterr()
    assert json.loads(msg.err)["confirmed"] and "2026" not in msg.out
    path=tmp_path/"second.txt"
    path.write_text("For the first 30 minutes the train ran steadily at 75.6 km/h, covering "
                    "37.8 km. Over the next 1315 seconds it travelled another 49.97 km. "
                    "That makes 87.77 km in all.")
    cli.main(["read",*public,str(path)])
    got=json.loads(capsys.readouterr().out)
    assert got["detected"] and got["bits"]==16 and got["value"]==2026
    cli.main(["example","pump",*public])
    marker=capsys.readouterr()
    assert json.loads(marker.err)["confirmed"]
    path.write_text(marker.out)
    cli.main(["read",*public,str(path)])
    got=json.loads(capsys.readouterr().out)
    assert got["detected"] and got["bits"]==0 and got["value"] is None
    cli.main(["edit",*public,"--message","парк","research/word_payload/sky.json"])
    body=capsys.readouterr()
    assert json.loads(body.err)["confirmed"]
    path.write_text("Об этом часто спрашивают дети."+body.out.partition(".")[2])
    cli.main(["read",*public,str(path)])
    got=json.loads(capsys.readouterr().out)
    assert got["detected"] and got["bits"]==64 and got["as_utf8"]=="парк"
    assert got["value"]==str(int.from_bytes("парк".encode(),"big"))
    cli.main(["order",*public,"--message","я","research/payload_wide/example.txt"])
    item=capsys.readouterr()
    assert json.loads(item.err)["confirmed"]
    lines=item.out.splitlines()
    lines[5]="Совсем другой утверждённый текст."
    path.write_text("\n".join(lines))
    cli.main(["read",*public,str(path)])
    got=json.loads(capsys.readouterr().out)
    assert got["detected"] and got["as_utf8"]=="я"


@pytest.mark.parametrize("line", [
    "ask --value 65536 x --models dummy","order --value -1","example train --message парк",
    "example train --bits 8","edit --message abcdefghi","edit --bits 16 --message a",
])
def test_bad_arguments(line):
    args=cli.cli().parse_args([*line.split(),"--demo-key","1"])
    with pytest.raises(ValueError):
        cli.payload(args)


def test_reject_unusable_parts(tmp_path):
    p=tmp_path/"parts.json"
    for malformed in [[], ["A"], [[]], [[["bad"]]], [[2]], [["abc",[3,"x"]]]]:
        p.write_text(json.dumps(malformed))
        with pytest.raises(ValueError):
            cli.read_parts(p)

def test_story_and_legacy_compatibility(tmp_path,capsys,monkeypatch):
    monkeypatch.setenv("WM_TOKENIZER","dummy")
    monkeypatch.setattr(cli,"vocabulary",lambda _: Toy())
    public=["--demo-key","2039"]
    cli.main(["story","--value","2026",*public])
    story=capsys.readouterr()
    assert json.loads(story.err)["confirmed"] and not any(c.isdigit() for c in story.out)
    path=tmp_path/"retyped.txt"
    path.write_text("Zoe lives in Vienna, and the other customer in Oslo bought a bucket.")
    cli.main(["read",*public,str(path)])
    got=json.loads(capsys.readouterr().out)
    assert got["detected"] and got["value"]==2026 and got["reader"]=="R10c"
    path.write_text("Just an ordinary phrase.")
    old=tmp_path/"old.wmkey"
    old.write_bytes(CombinedKey.fresh().to_bytes())
    old.chmod(0o600)
    cli.main(["read","--key-file",str(old),str(path)])
    assert json.loads(capsys.readouterr().out)["reader"]=="R5"
    with pytest.raises(SystemExit):
        cli.main(["story","--key-file",str(old)])


def test_game_loses_two_sentences_and_keeps_bytes(tmp_path,capsys,monkeypatch):
    monkeypatch.setenv("WM_TOKENIZER","dummy")
    monkeypatch.setattr(cli,"vocabulary",lambda _: Toy())
    public=["--demo-key","2039"]
    for rest,w,expected in [([],0,None),(["--message","парк"],64,"парк"),
                             (["--message","ABC","--theme","picnic"],24,"ABC"),(["--value",str(2**64-1)],64,None)]:
        cli.main(["game",*public,*rest])
        sent=capsys.readouterr()
        assert json.loads(sent.err)["confirmed"]
        path=tmp_path/"retyped.txt"
        path.write_text(sent.out.split(". ",2)[-1].lower().replace("  "," "))
        cli.main(["read",*public,str(path)])
        result=json.loads(capsys.readouterr().out)
        assert result["channels"]==["game"] and result["bits"]==w
        assert result.get("as_utf8")==expected
        if w==64 and expected is None:
            assert result["value"]==str(2**64-1)


def test_daylight_accepts_an_edited_name_without_tokenizer(tmp_path,capsys,monkeypatch):
    from wassermark import cities
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    key=["--demo-key","2039"]
    file=tmp_path/"retyped.txt"
    for lang in ("ru","de","en"):
        for args,bits,n in [([],0,None),(["--value","0"],8,0),(["--bits","16","--value","0"],16,0),
                            (["--message","OK"],16,20299)]:
            cli.main(["daylight",*key,"--lang",lang,*args])
            src=capsys.readouterr()
            assert json.loads(src.err)["confirmed"]
            name=next(m[0] for m in cities.TOKENS.finditer(src.out)
                      if cities.normalize(m[0]) in cities.vocabulary()[1])
            file.write_text(src.out.replace(name,"unknown",1).lower())
            cli.main(["read",*key,str(file)])
            out=json.loads(capsys.readouterr().out)
            assert out["detected"] and out["channels"]==["daylight"] and out["reader"]=="R10c"
            assert (out["bits"],out["value"])==(bits,n)


def test_legacy_r8_cli(tmp_path,capsys,monkeypatch):
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    old=tmp_path/"old.wmkey"
    old.write_bytes(UniversalKey.fresh().to_bytes())
    old.chmod(0o600)
    key=["--key-file",str(old)]
    cli.main(["events",*key,"--message","proof"])
    file=tmp_path/"events.txt"
    file.write_text(capsys.readouterr().out)
    cli.main(["read",*key,str(file)])
    received=json.loads(capsys.readouterr().out)
    assert received["reader"]=="R8" and received["as_utf8"]=="proof"
    with pytest.raises(SystemExit):
        cli.main(["daylight",*key])


def test_grammar_word_edit_and_erasures(tmp_path,capsys,monkeypatch):
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    args=["--demo-key","2039"]
    file=tmp_path/"words.txt"
    for extra,bits,value in [(["--value","2026"],16,2026),([],0,None),
                             (["--lang","en","--message","OK"],16,20299),(["--value","0"],8,0)]:
        cli.main(["grammar",*args,*extra])
        letter=capsys.readouterr()
        assert json.loads(letter.err)["confirmed"]
        texts=[letter.out]
        if value==2026:
            assert letter.out.strip()=="После бури рассеянный фермер нёс лёгкую коробку мимо площадки."
            texts.extend([letter.out.replace("лёгкую","тяжёлую"),
                          "после бури фермер нес коробку мимо площадки"])
        for t in texts:
            file.write_text(t)
            cli.main(["read",*args,str(file)])
            out=json.loads(capsys.readouterr().out)
            assert out["detected"] and out["channels"]==["grammar"] and out["reader"]=="R10c"
            assert (out["bits"],out["value"])==(bits,value)


def test_cli_prior_daylight_key(tmp_path,capsys,monkeypatch):
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    old=tmp_path/"prior.wmkey"
    old.write_bytes(DaylightKey.fresh().to_bytes())
    old.chmod(0o600)
    key=["--key-file",str(old)]
    cli.main(["daylight",*key,"--value","17"])
    file=tmp_path/"season.txt"
    file.write_text(capsys.readouterr().out)
    cli.main(["read",*key,str(file)])
    received=json.loads(capsys.readouterr().out)
    assert received["reader"]=="R9b" and received["value"]==17
    with pytest.raises(SystemExit):
        cli.main(["grammar",*key])
