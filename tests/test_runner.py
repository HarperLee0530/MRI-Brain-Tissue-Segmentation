import numpy as np
from src.experiments.runner import select_indices,save_json

def test_bounded_reproducible_sampling():
    mask=np.ones((5,5,5),bool)
    a=select_indices(mask,20,4043)
    assert len(a)==20 and np.array_equal(a,select_indices(mask,20,4043))
    assert len(select_indices(mask,None,4043))==125

def test_atomic_json(tmp_path):
    p=tmp_path/'sub'/'a.json'; save_json(p,{'test':[1,2]})
    assert p.exists() and not p.with_suffix('.json.tmp').exists()
