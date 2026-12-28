import json
import pytest
from scripts.pack_kernel import build


@pytest.mark.parametrize('device',['cpu','gpu','tpu'])
def test_private_single_accelerator(tmp_path,device):
    build(tmp_path,'trial','sample-test','research/tpu/probe.py',[],[],cpu=device=='cpu',tpu=device=='tpu')
    m=json.loads((tmp_path/'kernel-metadata.json').read_text())
    assert m['is_private'] and m['enable_gpu']==(device=='gpu') and m.get('enable_tpu',False)==(device=='tpu')


def test_conflicting_targets_fail(tmp_path):
    with pytest.raises(ValueError):
        build(tmp_path,'trial','sample-test','research/tpu/probe.py',[],[],cpu=True,tpu=True)


def test_post_stage_requires_allowlisted_source(tmp_path):
    import ast
    main='research/tpu/probe.py'
    reader='research/paired_prose/dmark_followup.py'
    post=dict(entry=reader,args=['input.json','output.json'])
    with pytest.raises(ValueError):
        build(tmp_path,'trial','sample-test',main,[],[],post=post)
    build(tmp_path,'trial','sample-test',main,[reader],[],post=post)
    book=json.loads((tmp_path/'run.ipynb').read_bytes())
    assert len(book['cells'])==3
    for cell in book['cells']:
        ast.parse(''.join(cell['source']))
    assert reader in ''.join(book['cells'][-1]['source'])
