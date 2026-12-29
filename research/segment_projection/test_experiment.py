import numpy as np

from research.segment_projection.experiment import collect,tally
from research.segment_projection.kernel import read,GRID


def test_graph_and_public_readback():
    for doc in (3,15):
        layout=collect(doc)
        assert layout.k=={3:167,15:75}[doc]
        for i,adj in enumerate(layout.neighbours):
            for j in adj[adj>=0]:
                assert i in layout.neighbours[j]
                assert abs(len(layout.en[i])-len(layout.en[j]))==1
                assert len(set(layout.paths[i])^set(layout.paths[j]))==1
        g=np.random.default_rng(doc).normal(size=(2,GRID,GRID))
        z=layout.proj.score(g)[1]
        for k,key in enumerate(g):
            i=z[k,:layout.k].argmax()
            from scipy.special import ndtr
            assert abs(read(' '.join(layout.phrases[i]),key)-ndtr(-z[k,i]))<1.e-10
        all_pass=np.ones_like(z)
        metrics=tally(layout,all_pass,.5)
        assert metrics['en']==metrics['de']==metrics['regroup_avg']==2
        assert metrics['regroup_all']==metrics['merge_all']==2
        all_pass[:,1:]=0.
        metrics=tally(layout,all_pass,.5)
        assert metrics['en']==2
        assert not any(metrics[k] for k in ('de','both','regroup_all','regroup_avg',
                                              'merge_all','merge_avg'))
