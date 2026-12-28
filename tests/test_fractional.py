from itertools import permutations

import numpy as np
import pytest
from scipy.special import ndtr

from wassermark.fractional import detect, mark, place_rows, position_map, read_rows, represent


@pytest.mark.parametrize('shape',['step','linear','left'])
@pytest.mark.parametrize('n,k',[(2,3),(7,3),(9,6),(12,6),(5,13),(16,16)])
def test_bases(n,k,shape):
    a=position_map(n,k,shape)
    np.testing.assert_allclose(np.linalg.norm(a,axis=1),1)
    assert np.min(a)>=0 and np.max(np.count_nonzero(a,axis=1))<=2
    if shape=='linear':
        np.testing.assert_allclose(a,a[::-1,::-1],atol=1.e-15)
        assert np.all(np.diff(a.argmax(axis=1))>=0)
    elif shape=='step':
        np.testing.assert_array_equal(a.argmax(axis=1),np.floor(k*(np.arange(n)+.5)/n))
    else:
        np.testing.assert_array_equal(a.argmax(axis=1),np.arange(n)*min(k,n)//n)


@pytest.mark.parametrize('n',range(2,8))
@pytest.mark.parametrize('shape',['step','linear'])
def test_exact_optimum_and_stability(n,shape):
    rng=np.random.default_rng(42+n)
    x=rng.normal(size=(n,9))
    key=rng.normal(size=(3,9))
    order=mark(x,key,shape=shape)
    by_row=represent(x)
    np.testing.assert_allclose(by_row@by_row.T,np.eye(n),atol=1.e-12)
    np.testing.assert_allclose(represent(x[order]),by_row[order],atol=1.e-12)
    expected=detect(x[order],key,shape=shape)
    assert sorted(order)==list(range(n))
    all_p=np.array(list(permutations(range(n))))
    field=position_map(n,3,shape)
    c=field-field.mean(0)
    vals=np.einsum('pij,ij->p',by_row[all_p],c@key)/np.linalg.norm(c)
    assert expected.z==pytest.approx(vals.max(),abs=1.e-11)
    assert expected.pvalue==pytest.approx(ndtr(-vals.max()))
    assert np.abs(vals.mean())<1.e-12
    if shape=='step':
        groups=field.argmax(axis=1)
        for group in range(3):
            assert np.all(np.diff(order[groups==group])>0)


@pytest.mark.parametrize('shape',['step','linear','left'])
@pytest.mark.parametrize('geometry',['U','R'])
def test_variable_lengths_and_closed_form_variance(shape,geometry):
    r=np.random.default_rng(472)
    key=r.normal(size=(6,32))
    x=r.normal(size=(16,32))
    order=mark(x,key,shape=shape,geometry=geometry)
    for m in (3,5,8,11,16):
        observed=x[order[:m]]
        u=represent(observed,geometry)
        a=position_map(m,len(key),shape)
        a-=a.mean(0)
        var=((a@a.T)*(u@u.T)).sum()
        z=np.trace(u@key.T@a.T)/np.sqrt(var)
        assert z==pytest.approx(detect(observed,key,shape=shape,geometry=geometry).z)
        assert z==pytest.approx(read_rows(u,key,shape=shape))


def test_degenerate_cases():
    key=np.arange(12.).reshape(3,4)
    for geometry in ('U','R'):
        assert mark(np.ones((4,4)),key,geometry=geometry) is None
        a=detect(np.ones((4,4)),key,geometry=geometry)
        assert a.abstained and a.pvalue==1
        assert mark(np.zeros((3,4)),key,geometry=geometry) is None
    for args in [(1,2),(2,1),(3,3,'bad')]:
        with pytest.raises(ValueError):
            position_map(*args)
    with pytest.raises(ValueError):
        place_rows(np.eye(3),key)
    with pytest.raises(ValueError):
        represent(np.eye(4),'unknown')
    with pytest.raises(ValueError):
        detect(np.array([[np.inf,0],[1,1]]),key)
