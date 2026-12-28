"""Small synthetic checks, with no external model or network dependency."""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')

from research.gfusion import core
from research.gfusion.check import check_blocks, check_schedule, tiny


def test_cache_matches_full_block_attention():
    report = check_blocks(tiny())
    assert report['positions'] == 48
    assert report['future_token_effect'] > .00001


def test_entropy_schedule_matches_independent_probabilities():
    report = check_schedule()
    assert 0 < report['simultaneous'] < report['tests']


def test_reveal_respects_masks_and_bad_logits():
    ids = torch.tensor([0, 3, 3])
    logits = torch.tensor([[2., 1., 0., 0.], [1., 1., 2., 8.], [20., 0., 2., 90.]])
    assert core.reveal(ids, logits, mask=3, gamma=.7) == ([2, 1], [0, 2])
    assert core.reveal(ids, logits, mask=3, gamma=0) == ([2], [0])
    assert core.reveal(ids, logits, mask=1) == ([], [])
    logits[2, 1] = torch.nan
    with pytest.raises(FloatingPointError):
        core.reveal(ids, logits, mask=3)


def test_device_budget_split():
    assert core.device_number('model.layers.12.mlp.gate.weight') == 0
    assert core.device_number('model.layers.13.mlp.gate.weight') == 1
    assert core.device_number('model.embed_tokens.weight') == 0
    assert core.device_number('model.norm.weight') == 1
    assert core.device_number('lm_head.weight') == 1
    with pytest.raises(ValueError):
        core.device_number('new_block.weight')


def test_eos_after_unfilled_slot(monkeypatch):
    net = tiny()

    def fake(net, ids, cache, *, keep=False):
        if keep:
            return None
        values = torch.zeros((1, 4, 96))
        # EOS is confirmed first. Only the position before EOS may be shown.
        values[0, 1, 4] = 8.
        values[0, 2, 2] = 12.
        values[0, 3, 3] = 7.
        return values

    monkeypatch.setattr(core, 'block_forward', fake)
    out = core.decode(net, [1, 7, 76, 80, 14], limit=9, block_size=4, mask=95, gamma=0)
    assert out['ids'] == [4] and out['eos']
    assert out['calls'] == 2 and out['prefill'] == 1
    assert out['events'][0]['position'] == 1
    assert out['events'][1]['position'] == 0


def test_partial_block_output_cap():
    net = tiny()
    out = core.decode(net, [1, 4, 5, 6, 8], limit=5, block_size=4, mask=95, eos=-1)
    assert len(out['ids']) == 5 and not out['eos']
    assert 95 not in out['ids']
    assert len(out['events']) == 7
    assert out['prefill'] == 1
    assert out['commits'] == 2


def test_synthetic_shard_identity_check(tmp_path):
    from research.gfusion.pilot import load_shard
    from safetensors.torch import save_file
    file = tmp_path / 'fake.safetensors'
    state = {'model.embed_tokens.weight': torch.ones(3, 5, dtype=torch.bfloat16),
             'lm_head.weight': torch.eye(4, dtype=torch.bfloat16)}
    save_file(state, file)
    copied = {}
    load_shard(file, set(state), state, copied, ['cpu', 'cpu'])
    assert all(v.dtype == torch.float16 and v.equal(state[k].half()) for k, v in copied.items())
    with pytest.raises(ValueError):
        load_shard(file, set(state), state, copied, ['cpu', 'cpu'])
    with pytest.raises(ValueError):
        load_shard(file, {'lm_head.weight'}, state, {}, ['cpu', 'cpu'])


def test_trace_rejects_duplicate_commits():
    from research.gfusion.pilot import check_trace
    r = dict(ids=[1], eos=True, calls=1, events=[dict(position=0, step=1, token=1),
                                               dict(position=1, step=1, token=2)])
    check_trace(r)
    r['events'].append(dict(r['events'][0]))
    with pytest.raises(ValueError):
        check_trace(r)
