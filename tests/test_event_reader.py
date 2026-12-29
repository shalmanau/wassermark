"""Public routing, backward formats and the full zero to eight-byte range."""
import json
from types import SimpleNamespace
import pytest
from wassermark import text_cli as cli
from wassermark.event_reader import EventCosts,UniversalReader,UniversalKey,event_request
from wassermark.joint_reader import JointKey
from wassermark import event_extra as lex


def test_private_formats(tmp_path):
    k=UniversalKey.fresh()
    raw=k.to_bytes()
    assert k==UniversalKey.from_bytes(raw)
    assert 'permutations' not in repr(k)
    with pytest.raises(ValueError):
        UniversalKey.demo(2).to_bytes()
    for bad in (b'',raw[:100],raw[:-1],raw+b'0',raw[:5]+bytes(187)+raw[192:]):
        with pytest.raises(ValueError):
            UniversalKey.from_bytes(bad)
    f=tmp_path/"old.wmkey"
    older=JointKey.fresh()
    f.write_bytes(older.to_bytes())
    f.chmod(0o600)
    assert cli.key_material(SimpleNamespace(key_file=f))==older
    with pytest.raises(ValueError):
        UniversalReader(None,older)


@pytest.mark.parametrize('bits',range(0,65,8))
def test_unknown_width_with_zero(tmp_path,monkeypatch,capsys,bits):
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    path=tmp_path/"plain"
    k=["--demo-key","2039"]
    opts=["--value","0","--bits",str(bits)] if bits else []
    cli.main(["events",*k,*opts])
    sent=capsys.readouterr()
    assert json.loads(sent.err)['confirmed']
    assert not any(c.isdigit() or not c.isprintable() for c in sent.out.rstrip())
    path.write_text("Мария. "+sent.out.lower().replace("ё","е"))
    cli.main(["read",*k,str(path)])
    received=json.loads(capsys.readouterr().out)
    assert received['reader']=='R10c' and received["channels"]==["events"]
    assert received['detected'] and received['bits']==bits
    if bits:
        assert received["hex"]=="00"*(bits//8)
        assert int(received["value"])==0
    else:
        assert received["value"] is None and "hex" not in received


def test_utf8_without_models(tmp_path,monkeypatch,capsys):
    monkeypatch.delenv("WM_TOKENIZER",raising=False)
    path=tmp_path/'private.wmkey'
    cli.main(['keygen',str(path)])
    opts=['--key-file',str(path)]
    cli.main(['events',*opts,'--message','парк'])
    sent=capsys.readouterr().out
    # Delete one full event and retype the others in the opposite order.
    sentences=sent.strip().split(". ")
    text=". ".join(reversed(sentences[2:-2]))+"."
    plain=tmp_path/'plain.txt'
    plain.write_text(text)
    cli.main(['read',*opts,str(plain)])
    result=json.loads(capsys.readouterr().out)
    assert result['bits']==64 and result["as_utf8"]=="парк"
    with pytest.raises(SystemExit):
        cli.main(['events',*opts,'--message','парус'])
    with pytest.raises(SystemExit):
        cli.main(['events',*opts,'--value',str(1<<64)])


def test_tight_price_and_plain_fallback():
    texts=[lex.render(rows) for rows in (
        ((1,1,1),(None,2,2)),((None,1,1),(2,2,None)))]
    for text in texts:
        rows,_,prices=event_request(text)
        assert isinstance(prices,EventCosts) and 0<prices.entities and 0<prices.events and prices.total<=.001
        assert UniversalReader(None,UniversalKey.demo(18)).evaluate(text).costs==prices
    with pytest.raises(ValueError,match="tokenizer"):
        UniversalReader(None,UniversalKey.demo(18)).detect("A short line.")
