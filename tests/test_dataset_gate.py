import numpy as np
import pytest
from src.data import load_data

def test_alignment_gate_blocks_missing_evidence(tmp_path,monkeypatch):
    monkeypatch.setattr(load_data,'ROOT',tmp_path)
    monkeypatch.setattr(load_data,'subjects',lambda:['example'])
    with pytest.raises(RuntimeError,match='Alignment not verified'):
        load_data.load_subject('example')

def test_real_ibsr_pairs_shapes_and_label_codes():
    ids=load_data.subjects()
    assert len(ids)==20
    for subject in ids:
        image,labels,spacing=load_data.load_subject(subject,require_verified=False)
        assert image.shape==labels.shape and image.ndim==3
        assert set(np.unique(labels))=={0,1,2,3}
        assert np.all(spacing>0)
        assert np.isfinite(image).all()
