from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from wassermark.cards import CardMarker,write_key,texts
from wassermark.cli import main
from wassermark.minilm import verify_model
from wassermark.smooth import smooth_key,smooth_log,smooth_reference
from wassermark.assignment import assign_items,calibrated_pvalue,slot_scores


@pytest.mark.parametrize('profile',['iid','ma1'])
def test_public_api_and_score(profile):
    vectors=np.random.default_rng(59).normal(size=(12,35))
    key=smooth_key(2027,12,35,profile)
    marker=CardMarker.demo(12,profile,35)
    perm=marker.order(vectors)
    np.testing.assert_array_equal(perm,assign_items(vectors,key))
    x=vectors[perm][1:-1]
    result=marker.detect(x)
    statistic=smooth_log(slot_scores(x,key),profile)
    assert result.valid and result.log_e==pytest.approx(statistic)
    ref=smooth_reference(10,12,profile)
    assert result.pvalue==calibrated_pvalue(statistic,ref)
    assert marker.order(np.ones_like(vectors)) is None
    assert not marker.detect(np.ones_like(vectors)).valid
    with pytest.raises(ValueError):
        marker.order(x)


def test_keys_are_private_and_not_overwritten(tmp_path):
    file=tmp_path/'one.wmkey'
    write_key(file)
    first=file.read_bytes()
    assert file.stat().st_mode & 0o077==0
    with pytest.raises(FileExistsError):
        write_key(file)
    assert file.read_bytes()==first
    marker=CardMarker.load(file)
    assert marker.profile=='ma1' and marker.key.shape==(12,384)
    other=tmp_path/'two.wmkey'
    write_key(other,8,'iid')
    assert CardMarker.load(other).key.shape==(8,384)
    assert not np.array_equal(marker.key[:8],CardMarker.load(other).key)


def test_incorrect_key_and_model(tmp_path):
    np.savez(tmp_path/'bad.npz',version=0,base=np.eye(2),profile='ma1')
    with pytest.raises(ValueError):
        CardMarker.load(tmp_path/'bad.npz')
    with pytest.raises(ValueError):
        CardMarker(np.array([[np.inf],[1]]))
    with pytest.raises(ValueError):
        CardMarker.demo(slots=1)
    with pytest.raises(ValueError):
        CardMarker.demo(profile='other')
    (tmp_path/'onnx').mkdir()
    (tmp_path/'onnx/model_quint8_avx2.onnx').write_bytes(b'wrong')
    with pytest.raises(ValueError):
        verify_model(tmp_path)


@pytest.mark.parametrize('items',[[],['x'],[23,24],['y',' '],['x',{}],{'text':'x'}])
def test_bad_input(items):
    with pytest.raises(ValueError):
        texts(items)


def test_cli_roundtrip_offline(tmp_path,monkeypatch,capsys):
    from wassermark import cli
    class Encoder:
        def __init__(self,path):
            self.tokenizer=SimpleNamespace(encode=lambda x:SimpleNamespace(overflowing=len(x)>60))
        def encode(self,s):
            return np.random.default_rng(sum(s.encode())).standard_normal(384)
    monkeypatch.setattr(cli,'MiniLM',Encoder)
    source=tmp_path/'source.json'
    target=tmp_path/'marked.json'
    data=[{'text':f'item {chr(65+i)}','answer':i,'tags':['a',i]} for i in range(12)]
    source.write_text(json.dumps(data))
    key=tmp_path/'original.wmkey'
    assert main(['keygen',str(key)])==0
    opts=['--model',str(tmp_path),'--key',str(key)]
    assert main(['mark',str(source),*opts,'--out',str(target)])==0
    assert main(['mark',str(source),*opts,'--out',str(target)])==2
    assert Counter(map(json.dumps,json.loads(target.read_text())))==Counter(map(json.dumps,data))
    assert main(['detect',str(target),*opts])==0
    got=json.loads(capsys.readouterr().out)
    assert got['valid'] is True and got['n_items']==12 and got['n_slots']==12 and not got['demo_key']
    source.write_text(json.dumps(['x']*12))
    assert main(['mark',str(source),*opts])==2
    source.write_text(json.dumps(['y'*129]*12))
    assert main(['mark',str(source),*opts])==2


@pytest.mark.parametrize('profile',['u6','r6'])
def test_six_anchors_work_without_original_length(tmp_path,profile):
    from wassermark.fractional import mark, detect
    key=tmp_path/'relative.wmkey'
    write_key(key,profile=profile)
    marker=CardMarker.load(key)
    assert marker.profile==profile and marker.key.shape==(6,384)
    assert marker.relative
    for n in (3,7,9,12,16,24,32):
        x=np.random.default_rng(59+n).normal(size=(n,384))
        order=marker.order(x)
        np.testing.assert_array_equal(order,mark(x,marker.key,geometry=profile[0].upper()))
        observed=x[order[1:]]
        reading=marker.detect(observed)
        assert not hasattr(reading,'n_slots')
        assert reading.n_items==n-1 and reading.valid
        assert reading.pvalue==detect(observed,marker.key,geometry=profile[0].upper()).pvalue
    assert not marker.detect(np.ones((9,384))).valid
    with pytest.raises(ValueError):
        write_key(tmp_path/'bad.wmkey',12,profile=profile)
    with pytest.raises(ValueError):
        CardMarker(np.eye(7),profile)
    with pytest.raises(ValueError):
        marker.order(np.eye(33,384))


def test_demo_relative_cli(tmp_path,monkeypatch,capsys):
    from wassermark import cli
    class Encoder:
        def __init__(self,path):
            self.tokenizer=SimpleNamespace(encode=lambda x:SimpleNamespace(overflowing=False))
        def encode(self,s):
            return np.random.default_rng(int(s)+17).standard_normal(384)
    monkeypatch.setattr(cli,'MiniLM',Encoder)
    source=tmp_path/'source.json'
    target=tmp_path/'marked.json'
    records=[str(i) for i in range(13)]
    source.write_text(json.dumps(records))
    opts=['--model',str(tmp_path),'--demo-relative']
    assert main(['mark',str(source),*opts,'--out',str(target)])==0
    rows=json.loads(target.read_text())
    assert Counter(records)==Counter(rows)
    target.write_text(json.dumps(rows[1:-2]))
    assert main(['detect',str(target),*opts])==0
    result=json.loads(capsys.readouterr().out)
    assert result['n_items']==10 and result['mode']=='u6:random-key-normal' and result['demo_key']
    assert 0<result['pvalue']<=1 and 'n_slots' not in result
