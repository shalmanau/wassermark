"""The scheduler and top-k hook should be testable with no model downloads."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")

from wassermark.diffusion import sample_ar, sample_mdlm


class Tiny:
    mask_id, eos_id = 5, 4

    def __init__(self):
        self.calls = 0

    def __call__(self, x, positions):
        self.calls += 1
        assert x.gather(1, positions).eq(self.mask_id).all()
        # EOS and MASK are attractive on purpose, but must be excluded.
        return torch.tensor([0.0, 0.1, 0.2, 0.3, 5.0, 10.0]).expand(*positions.shape, 6)


class AR:
    def __call__(self, input_ids, past_key_values, use_cache):
        assert use_cache
        if past_key_values is not None:
            assert input_ids.shape[1] == 1
        scores = torch.tensor([0.0, 0.1, 0.2, 0.3, 5.0, 10.0])
        return SimpleNamespace(
            past_key_values=True, logits=scores.expand(*input_ids.shape, 6)
        )


@pytest.mark.parametrize("schedule", ["random", "confidence"])
@pytest.mark.parametrize("boundaries", [True, False])
def test_mdlm_shared_sampling(schedule, boundaries):
    x = torch.tensor([[2, 3], [3, 1]])
    opts = dict(n_tokens=9, steps=4, seed=2, top_k=4, boundaries=boundaries, schedule=schedule)
    mdlm = Tiny()
    plain = sample_mdlm(mdlm, x, **opts)
    assert mdlm.calls == 4
    assert plain.ids.shape == (2, 9)
    assert torch.all((plain.ids >= 0) & (plain.ids < 4))
    assert torch.equal(plain.kl, torch.zeros_like(plain.kl))
    assert torch.equal(plain.ids, sample_mdlm(mdlm, x, bias=torch.zeros(4), **opts).ids)
    biased = sample_mdlm(mdlm, x, bias=torch.tensor([100., 0., 0., 0.]), **opts)
    assert biased.ids.eq(0).all()
    assert torch.allclose(biased.kl, biased.base_nll, atol=1e-6)
    assert torch.equal(x, torch.tensor([[2, 3], [3, 1]]))


def test_same_distribution_and_bias_across_decoders():
    x = torch.tensor([[1], [3]])
    opts = dict(n_tokens=8, seed=7, top_k=4, bias=torch.tensor([-1., 0., 1., 0.]))
    # At equal confidence, the stable sort keeps left-to-right order.
    ar = sample_ar(AR(), x, vocab_size=4, **opts)
    dlm = sample_mdlm(Tiny(), x, steps=8, **opts)
    assert torch.equal(ar.ids, dlm.ids)
    assert torch.allclose(ar.kl, dlm.kl)
    assert torch.allclose(ar.base_nll, dlm.base_nll)


def test_invalid_schedule():
    for opts in (dict(steps=33), dict(schedule="unknown"), dict(top_k=5), dict(temperature=0)):
        with pytest.raises(ValueError):
            sample_mdlm(Tiny(), torch.tensor([[0]]), **opts)
